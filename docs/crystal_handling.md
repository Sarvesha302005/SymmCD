# How a crystal is handled in this repository

This document follows one crystal through the whole codebase, from the raw dataset record to the CIF file returned to the user. It shows the code that handles it at each step, and the actual form the crystal takes there.

The running example is **LiCoO₂**, the layered lithium-ion cathode (space group R-3m, number 166). It is one of the test fixtures (`tests/fixtures/build_fixtures.py`, id `mp-2002`).

All code excerpts are copied from the repository with file and line numbers. Numbers for LiCoO₂ use the fixture's lattice (a = 2.82 Å, c = 14.05 Å) and oxygen height (z = 0.24).

---

## Contents

1. [The journey at a glance](#1-the-journey-at-a-glance)
2. [Raw record from the dataset](#2-raw-record-from-the-dataset)
3. [pymatgen Structure](#3-pymatgen-structure)
4. [Cleaning checks](#4-cleaning-checks)
5. [Standardization to a primitive Niggli cell](#5-standardization-to-a-primitive-niggli-cell)
6. [Storage in parquet](#6-storage-in-parquet)
7. [The symmetric form (featurization)](#7-the-symmetric-form-featurization)
8. [Tokens and tensors for the model](#8-tokens-and-tensors-for-the-model)
9. [Noise during training](#9-noise-during-training)
10. [How the network sees the crystal](#10-how-the-network-sees-the-crystal)
11. [Generating a crystal](#11-generating-a-crystal)
12. [Back to a full crystal (decoding)](#12-back-to-a-full-crystal-decoding)
13. [Screening and the CIF output](#13-screening-and-the-cif-output)
14. [Summary of the representations](#14-summary-of-the-representations)

---

## 1. The journey at a glance

```
LeMat / Energy-GNoME record          lattice vectors + Cartesian positions + element names
        │  src/data/lemat.py, clean.py
        ▼
pymatgen Structure                    12 atoms (conventional hexagonal cell)
        │  clean.py  check_structure()
        ▼
filters passed?                       elements allowed, sites ≥ 0.5 Å apart, ≤ 100 sites
        │  clean.py  standardize()
        ▼
primitive Niggli cell                 4 atoms, space group 166
        │  utils/chem.py  structure_to_arrays()
        ▼
parquet row                           lattice[9], frac_coords[12], atomic_numbers[4]
        │  model/symmcd/symmetry.py  featurize()
        ▼
symmetric form                        space group 166, a = b = 2.82, c = 14.05, γ = 120°,
                                      3 sites: Li (3a), Co (3b), O (6c)
        │  model/symmcd/dataset.py
        ▼
model tensors                         24 slots: species, Wyckoff, positions; 6 lattice numbers
        │  model/symmcd/model.py  (training: add noise, learn to remove it)
        │  model/symmcd/model.py  sample()  (generation: start from noise)
        ▼
generated symmetric form              space group + lattice + sites
        │  model/symmcd/io.py  decode()  →  symmetry.py  to_structure()
        ▼
pymatgen Structure                    full cell, rebuilt by symmetry
        │  src/infer/screen.py, rank.py
        ▼
CIF file                              outputs/<request_id>/rank1_<formula>.cif
```

---

## 2. Raw record from the dataset

LeMat-Bulk stores each crystal as an OPTIMADE record. The fields that describe the structure:

| Field | Meaning | LiCoO₂ example |
|---|---|---|
| `lattice_vectors` | the three cell edge vectors, in Å | 3 × 3 numbers for a hexagonal cell, a = 2.82 Å, c = 14.05 Å |
| `cartesian_site_positions` | x, y, z of every atom, in Å | 12 rows |
| `species_at_sites` | element of every atom | `["Li", "Li", "Li", "Co", "Co", "Co", "O", "O", "O", "O", "O", "O"]` |
| `nsites` | number of atoms | 12 |
| `energy` | DFT total energy of the cell, eV | one number |

The convex-hull table (LeMat-Bulk-DFT-Hull-All) gives `dft_hull` for the same `immutable_id`. Energy-GNoME instead provides each crystal as a CIF file.

---

## 3. pymatgen Structure

The record is turned into a pymatgen `Structure`, which holds the lattice, the atoms and their positions, and provides distances, symmetry tools and file writers.

[`src/data/lemat.py:9-15`](../src/data/lemat.py#L9-L15)
```python
def raw_to_structure(rec: dict):
    """LeMat OPTIMADE record -> pymatgen Structure (cartesian positions in Å)."""
    from pymatgen.core import Lattice, Structure

    lat = np.asarray([list(v) for v in rec["lattice_vectors"]], dtype=float)
    pos = np.asarray([list(v) for v in rec["cartesian_site_positions"]], dtype=float)
    return Structure(Lattice(lat), list(rec["species_at_sites"]), pos, coords_are_cartesian=True)
```

Energy-GNoME CIFs are read with `Structure.from_file(path)` in `clean_egnome_record()` ([`clean.py:137`](../src/data/clean.py#L137)).

**Form here:** LiCoO₂ as 12 atoms in the conventional hexagonal cell.

---

## 4. Cleaning checks

Before anything else, a crystal must pass structural checks.

[`src/data/clean.py:50-59`](../src/data/clean.py#L50-L59)
```python
def check_structure(s, ccfg) -> str | None:
    """Return a rejection reason or None if the structure passes the structural filters."""
    els = [e.symbol for e in s.composition.elements]
    if has_forbidden_elements(els, ccfg.drop_noble_gases, ccfg.drop_f_block, ccfg.extra_forbidden_elements):
        return "forbidden_elements"
    if len(s) > ccfg.max_nsites:
        return "too_many_sites"
    if min_interatomic_distance(s) < ccfg.min_dist:
        return "sites_too_close"
    return None
```

| Check | Config | LiCoO₂ |
|---|---|---|
| No noble gases, no f-block elements | `data.clean.drop_noble_gases`, `drop_f_block` | Li, Co, O: passes |
| At most 100 atoms | `data.clean.max_nsites` | 12: passes |
| No two atoms closer than 0.5 Å | `data.clean.min_dist` | shortest bond about 1.9 Å: passes |

`clean_lemat_record()` ([`clean.py:73`](../src/data/clean.py#L73)) also rejects records that aren't 3D, have no hull value, or have a hull value outside the allowed range. Every rejection reason is counted in `reports/stage_clean.json`.

---

## 5. Standardization to a primitive Niggli cell

The same crystal can be written with many different cells. Standardization picks one: the smallest repeating cell (primitive), chosen by a fixed rule (Niggli reduction).

[`src/data/clean.py:32-47`](../src/data/clean.py#L32-L47)
```python
def standardize(s, symprec: float):
    """spglib primitive standard cell -> Niggli reduced. Returns (structure, spacegroup) or (None, None)."""
    import spglib
    from pymatgen.core import Lattice, Structure

    cell = (s.lattice.matrix, s.frac_coords, s.atomic_numbers)
    try:
        prim = spglib.standardize_cell(cell, to_primitive=True, no_idealize=False, symprec=symprec)
        if prim is None:
            return None, None
        ds = spglib.get_symmetry_dataset(prim, symprec=symprec)
        ps = Structure(Lattice(prim[0]), [int(z) for z in prim[2]], prim[1])
        ps = ps.get_reduced_structure("niggli")
        return ps, int(ds.number) if ds is not None else 1
    except Exception:
        return None, None
```

| Step | Tool | Effect on LiCoO₂ |
|---|---|---|
| Find symmetry, standard primitive cell | spglib, tolerance 0.1 Å | 12 atoms → 4 atoms (1 Li, 1 Co, 2 O); space group 166 |
| Niggli reduction | pymatgen | one standard choice of cell edges |

**Form here:** LiCoO₂ as 4 atoms in a rhombohedral cell, space group 166.

---

## 6. Storage in parquet

For storage, a structure is flattened into three plain lists, which keeps the tables compact and fast to read.

[`src/utils/chem.py:43-48`](../src/utils/chem.py#L43-L48)
```python
def structure_to_arrays(s) -> dict:
    return {
        "lattice": s.lattice.matrix.reshape(-1).astype(float).tolist(),
        "frac_coords": s.frac_coords.reshape(-1).astype(float).tolist(),
        "atomic_numbers": [int(z) for z in s.atomic_numbers],
    }
```

[`src/data/schema.py`](../src/data/schema.py), `STRUCTURE_FIELDS`
```python
STRUCTURE_FIELDS = [
    pa.field("lattice", pa.list_(pa.float64())),
    pa.field("frac_coords", pa.list_(pa.float64())),
    pa.field("atomic_numbers", pa.list_(pa.int16())),
]
```

| Column | Content | LiCoO₂ |
|---|---|---|
| `lattice` | 9 numbers: the 3 × 3 cell matrix, row by row, in Å | 9 numbers |
| `frac_coords` | 3 numbers per atom: position as fractions of the cell edges | 12 numbers |
| `atomic_numbers` | 1 number per atom | `[3, 27, 8, 8]` |

`_base_record()` ([`clean.py:62`](../src/data/clean.py#L62)) stores these next to scalar columns: formula, elements, chemical system, `nsites` (4), `spacegroup` (166), volume per atom and +U setting. Later stages add hull, voltage, capacity, weight and split.

Any stage that needs the structure again rebuilds it exactly:

[`src/utils/chem.py:35-40, 51-52`](../src/utils/chem.py#L35-L52)
```python
def structure_from_arrays(lattice, frac, numbers):
    from pymatgen.core import Lattice, Structure

    lat = np.asarray(lattice, dtype=float).reshape(3, 3)
    fr = np.asarray(frac, dtype=float).reshape(-1, 3)
    return Structure(Lattice(lat), [int(z) for z in numbers], fr)

def structure_from_row(row) -> "Structure":
    return structure_from_arrays(row["lattice"], row["frac_coords"], row["atomic_numbers"])
```

This is used by `merge` (overlap matching), `voltage_mining` (host matching) and the screening novelty check.

**Form here:** one row of `data/interim/clean.parquet`, later of `data/processed/master.parquet`.

---

## 7. The symmetric form (featurization)

The model doesn't work with the full list of atoms. It works with the crystal's **symmetric form**:
- the space group
- the cell shape
- one representative atom per group of symmetry-equivalent atoms (the *asymmetric unit*), each tagged with the kind of symmetry site it sits on (its *Wyckoff position*)

The conversion happens in `build_features()` at the start of stage `train_a`, which calls `featurize()` for every row.

[`src/model/symmcd/symmetry.py:197-231`](../src/model/symmcd/symmetry.py#L197-L231)
```python
def featurize(lattice: np.ndarray, frac: np.ndarray, numbers: np.ndarray,
              symprec: float = 0.1, tol: float = 1e-3) -> SymmetricCrystal | None:
    """Structure -> SymmetricCrystal. Returns None if symmetry analysis is inconsistent."""
    cell = (np.asarray(lattice, float), np.asarray(frac, float), np.asarray(numbers, int))
    std = spglib.standardize_cell(cell, to_primitive=False, no_idealize=False, symprec=symprec)
    if std is None:
        return None
    s_lat, s_frac, s_num = std
    ds = spglib.get_symmetry_dataset((s_lat, s_frac, s_num), symprec=1e-3)
    if ds is None:
        return None
    sg = int(ds.number)
    if int(ds.hall_number) != default_hall_numbers()[sg]:
        return None
    from pymatgen.core import Lattice

    params = np.array(Lattice(s_lat).parameters, dtype=np.float64)
    params = constrain_params(params, sg)
    reps = sorted(set(int(i) for i in ds.equivalent_atoms))
    species, coords, keys = [], [], []
    total = 0
    for r in reps:
        x = np.mod(np.asarray(s_frac[r], float), 1.0)
        p, idx, off = canonical_site(x, sg, tol)
        mult = len(orbit(p, sg, tol))
        if mult != int(np.sum(ds.equivalent_atoms == r)):
            return None
        total += mult
        species.append(int(s_num[r]))
        coords.append(p)
        keys.append(WyckoffKey(sg, str(ds.wyckoffs[r]), idx, off))
    if total != len(s_num):
        return None
    return SymmetricCrystal(sg=sg, params=params, species=np.array(species), frac=np.array(coords),
                            wyckoff=keys, n_conv_sites=total)
```

What each part does:

| Lines | Step | LiCoO₂ |
|---|---|---|
| 201–204 | Convert to the **conventional** cell, the setting where symmetry operations and Wyckoff positions are defined | back to the 12-atom hexagonal cell |
| 205–210 | Detect the space group; require spglib's default setting so every crystal of a group uses the same operations | 166 (R-3m) |
| 213–214 | Cell parameters, with crystal-system rules applied | a = b = 2.82 Å, c = 14.05 Å, α = β = 90°, γ = 120° |
| 215 | One representative per group of equivalent atoms | 3 groups: the Li atoms, the Co atoms, the O atoms |
| 220 | Choose the **canonical** representative of each group (below) | Li at (0, 0, 0), Co at (0, 0, ½), O at (⅓, ⅔, 0.9067), one of the six equivalent oxygens |
| 221–224 | Check that copying each representative by symmetry gives the right number of atoms; otherwise reject | Li → 3, Co → 3, O → 6 |
| 227 | Record its Wyckoff position | Li 3a, Co 3b, O 6c |
| 228–229 | Check the total | 3 + 3 + 6 = 12 ✓ |

### The helper functions

**Copies of an atom under symmetry** — [`symmetry.py:89-96`](../src/model/symmcd/symmetry.py#L89-L96)
```python
def orbit(x: np.ndarray, sg: int, tol: float = 1e-3) -> np.ndarray:
    """Unique images of fractional point ``x`` under the space group (mod 1)."""
    R, t = sg_ops(sg)
    imgs = np.mod(np.einsum("nij,j->ni", R, x) + t, 1.0)
    same = np.all(np.abs(_wrap_diff(imgs[:, None, :] - imgs[None, :, :])) < tol, axis=-1)
    # keep image i iff no earlier image j<i coincides with it
    first = ~np.any(np.tril(same, k=-1), axis=1)
    return imgs[first]
```
It applies every symmetry operation (rotation R, translation t) to the point, wraps the results into the cell, and removes duplicates. For O in LiCoO₂: 36 operations give 6 distinct positions.

**Operations that leave an atom in place** — [`symmetry.py:99-108`](../src/model/symmcd/symmetry.py#L99-L108)
```python
def stabilizer(x: np.ndarray, sg: int, tol: float = 1e-3) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Indices of ops fixing ``x`` (mod 1) and their integer offsets n_s = g(x) - x."""
    R, t = sg_ops(sg)
    imgs = np.einsum("nij,j->ni", R, x) + t
    diff = imgs - x
    offs = np.round(diff)
    ok = np.all(np.abs(diff - offs) < tol, axis=1)
    idx = tuple(int(i) for i in np.nonzero(ok)[0])
    off = tuple(int(v) for i in idx for v in offs[i])
    return idx, off
```
An atom on a special site (on a mirror plane or rotation axis) is mapped onto itself by more than just the identity. These operations define where it is allowed to move.

**Where the atom may move** — [`symmetry.py:111-122`](../src/model/symmcd/symmetry.py#L111-L122)
```python
def projection_from(idx: tuple[int, ...], off: tuple[int, ...], sg: int) -> tuple[np.ndarray, np.ndarray]:
    R, t = sg_ops(sg)
    offs = np.asarray(off, dtype=np.float64).reshape(-1, 3)
    P = R[list(idx)].mean(axis=0)
    p = (t[list(idx)] - offs).mean(axis=0)
    return P.astype(np.float64), p.astype(np.float64)
```
Averaging those operations gives a formula, `x → P·x + p`, that moves any point onto the atom's allowed positions:

| Site | Allowed positions | LiCoO₂ |
|---|---|---|
| 3a, 3b | a single point, P = 0 | Li and Co cannot move at all |
| 6c | a line parallel to the c axis, so only z is free | O can slide up and down only. For the chosen oxygen, P = diag(0, 0, 1) and p = (⅓, ⅔, 0): the line x = ⅓, y = ⅔ |

**Picking one representative consistently** — [`symmetry.py:137-146`](../src/model/symmcd/symmetry.py#L137-L146)
```python
def canonical_site(x: np.ndarray, sg: int, tol: float = 1e-3) -> tuple[np.ndarray, tuple, tuple]:
    """Pick the canonical orbit member (lexicographically smallest stabilizer/offsets)."""
    best = None
    for p in orbit(x, sg, tol):
        idx, off = stabilizer(p, sg, tol)
        key = (idx, off)
        if best is None or key < best[0]:
            best = (key, p)
    (idx, off), p = best
    return p, idx, off
```
Any of the 6 oxygens could represent its group. This always picks the same one, so every LiCoO₂-like crystal gets the same Wyckoff description, whichever atom spglib happened to list first.

**Cell-shape rules** — [`symmetry.py:168-176`](../src/model/symmcd/symmetry.py#L168-L176)
```python
def constrain_params(params: np.ndarray, sg: int) -> np.ndarray:
    rule = LATTICE_TIES[crystal_system(sg)]
    p = np.array(params, dtype=np.float64)
    for dst, src in rule["tie"].items():
        p[dst] = p[src]
    for i, v in rule["fixed"].items():
        p[i] = v
    return p
```
Space group 166 is trigonal (hexagonal axes), so b is set equal to a, α = β = 90° and γ = 120°. Only a and c are free.

### Wyckoff vocabulary

Each distinct Wyckoff key becomes an integer token, stored with its projection P, p.

[`src/model/symmcd/vocab.py:34-43`](../src/model/symmcd/vocab.py#L34-L43)
```python
    def add(self, k: WyckoffKey) -> int:
        key = k.token_key
        if key not in self.index:
            P, p = projection_from(k.stab, k.offsets, k.sg)
            n_ops = len(sg_ops(k.sg)[0])
            self.tokens.append({"key": key, "sg": k.sg, "letter": k.letter, "stab": list(k.stab),
                                "offsets": list(k.offsets), "P": P.reshape(-1).tolist(), "p": p.tolist(),
                                "mult": int(n_ops // max(len(k.stab), 1))})
            self.index[key] = len(self.tokens) + 1
        return self.index[key]
```

**Form here:** LiCoO₂ as

```text
space group   166
lattice       a = 2.82, b = 2.82, c = 14.05 Å,  α = 90°, β = 90°, γ = 120°
sites         Li  (0, 0, 0)     Wyckoff 3a  → token for "166:a:…"
              Co  (0, 0, 0.5)   Wyckoff 3b  → token for "166:b:…"
              O   (⅓, ⅔, 0.9067)  Wyckoff 6c  → token for "166:c:…"
```

3 sites instead of 12 atoms. Every record, together with its metadata (split, weight, labels), is pickled to `data/processed/symm_features.pkl`.

---

## 8. Tokens and tensors for the model

A neural network needs fixed-size numeric tensors, so each symmetric crystal is padded to K = 24 site slots and converted to numbers.

**Element tokens** — [`vocab.py`](../src/model/symmcd/vocab.py)
```python
SPECIES_NULL, SPECIES_MASK = 0, 1
MAX_Z = 103
N_SPECIES = MAX_Z + 2
# wyckoff: 0 = NULL, 1 = MASK, tokens from 2
WY_NULL, WY_MASK = 0, 1

def z_to_tok(z: int) -> int:
    return int(z) + 1
```
Token 0 means "empty slot", token 1 means "hidden" (used during diffusion), and element Z gets token Z + 1.

**Cell shape as numbers** — [`dataset.py:17-20`](../src/model/symmcd/dataset.py#L17-L20)
```python
def natural_lattice(params: np.ndarray) -> np.ndarray:
    """[a,b,c,alpha,beta,gamma] -> [ln a, ln b, ln c, alpha, beta, gamma]."""
    p = np.asarray(params, dtype=np.float64)
    return np.concatenate([np.log(p[:3]), p[3:]]).astype(np.float32)
```
Logarithms put small and large cells on a similar scale. The model later standardizes these six numbers with the training-set mean and standard deviation.

**One training example** — [`dataset.py:65-81`](../src/model/symmcd/dataset.py#L65-L81)
```python
    def __getitem__(self, i: int) -> dict:
        r = self.records[i]
        n = len(r["species"])
        K = self.K
        species = np.full(K, SPECIES_NULL, dtype=np.int64)
        wy = np.full(K, WY_NULL, dtype=np.int64)
        frac = self.rng.random((K, 3)).astype(np.float32)  # padding coords are noise (masked in loss)
        species[:n] = [z_to_tok(z) for z in r["species"]]
        wy[:n] = r["wyckoff"]
        frac[:n] = r["frac"]
        vals, pres = condition_vector(r, self.ion_vocab, self.use_cathode_conds, self.use_source_token)
        return {
            "species": torch.from_numpy(species), "wyckoff": torch.from_numpy(wy), "frac": torch.from_numpy(frac),
            "sg": torch.tensor(int(r["sg"])), "lattice": torch.from_numpy(natural_lattice(r["params"])),
            "weight": torch.tensor(float(r.get("weight") or 1.0), dtype=torch.float32),
            "cond_values": torch.from_numpy(vals), "cond_present": torch.from_numpy(pres),
        }
```

**Form here (LiCoO₂):**

| Tensor | Shape | Value |
|---|---|---|
| `species` | [24] | `[4, 28, 9, 0, 0, … 0]` (Li → 4, Co → 28, O → 9, then 21 empty slots) |
| `wyckoff` | [24] | `[t_3a, t_3b, t_6c, 0, … 0]` (three vocabulary tokens, then empty) |
| `frac` | [24, 3] | rows 1–3: (0, 0, 0), (0, 0, 0.5), (0.3333, 0.6667, 0.9067); rows 4–24: random, ignored by the loss |
| `sg` | scalar | 166 |
| `lattice` | [6] | `[1.037, 1.037, 2.643, 90, 90, 120]` (ln 2.82, ln 2.82, ln 14.05, angles) |
| `weight` | scalar | 1.0 for DFT data, 0.5 for a cross-database pair, ≈ 0.3 × confidence for Energy-GNoME data |
| `cond_values`, `cond_present` | [6] each | ion, voltage, capacity, e_hull, ΔV, source, with flags for which are known |

`collate()` stacks a batch of these into tensors of shape [B, 24], [B, 24, 3], [B, 6] and so on.

---

## 9. Noise during training

During training each part of the crystal is corrupted in a way that suits it. This happens in `SymmCD.loss()` ([`model.py:94`](../src/model/symmcd/model.py#L94)).

| Part | Corruption | LiCoO₂ at noise level t = 0.5 |
|---|---|---|
| Elements and Wyckoff tokens | each slot hidden (token MASK) with probability t | about half of the 3 real slots shown as "unknown" |
| Positions | wrapped random displacement, kept on each atom's allowed subspace | Li and Co stay fixed (their sites are points); O moves only along c |
| Lattice | Gaussian noise on the free parameters only | only a and c are noised; b stays tied to a, γ stays 120° |

The two functions that keep positions on their allowed subspace:

[`model.py:76-85`](../src/model/symmcd/model.py#L76-L85)
```python
    def _project_disp(self, disp, wy, on_sub):
        """Project a fractional displacement onto the Wyckoff subspace (linear part of the projection)."""
        P = self.wy_P[wy]                                   # B,K,3,3
        proj = torch.einsum("bkxy,bky->bkx", P, disp)
        return torch.where(on_sub[..., None], proj, disp)

    def _place(self, x, wy, sel):
        """Move x onto its Wyckoff subspace (affine projection) where ``sel``."""
        y = wrap01(torch.einsum("bkxy,bky->bkx", self.wy_P[wy], x) + self.wy_p[wy])
        return torch.where(sel[..., None], y, x)
```
`_project_disp` multiplies a movement by P. For the oxygen site that keeps only its c component; for Li and Co it gives zero. `_place` snaps a position directly onto the site with `P·x + p`.

The lattice rules are re-applied the same way, in torch:

[`geometry.py:29-34`](../src/model/symmcd/geometry.py#L29-L34)
```python
def constrain_natural(nat: torch.Tensor, sg: torch.Tensor, tabs: dict[str, torch.Tensor]) -> torch.Tensor:
    ln_a, ln_b, ln_c = nat[:, 0], nat[:, 1], nat[:, 2]
    ln_b = torch.where(tabs["tie_b"][sg], ln_a, ln_b)
    ln_c = torch.where(tabs["tie_c"][sg], ln_a, ln_c)
    ang = torch.where(tabs["fixed"][sg], tabs["fixed_val"][sg], nat[:, 3:])
    return torch.cat([torch.stack([ln_a, ln_b, ln_c], -1), ang], -1)
```

So even a heavily corrupted LiCoO₂ is still a valid R-3m crystal. The model learns to undo the corruption.

---

## 10. How the network sees the crystal

The network needs real distances between atoms, so it rebuilds the neighbourhood of each site from the symmetric form.

First the six lattice numbers become a 3 × 3 cell matrix:

[`geometry.py:56-68`](../src/model/symmcd/geometry.py#L56-L68)
```python
def lattice_matrix(params: torch.Tensor) -> torch.Tensor:
    """[a,b,c,alpha,beta,gamma] (Å, deg) -> row-vector lattice matrices (B,3,3)."""
    a, b, c = params[:, 0], params[:, 1], params[:, 2]
    al, be, ga = torch.deg2rad(params[:, 3]), torch.deg2rad(params[:, 4]), torch.deg2rad(params[:, 5])
    ca, cb, cg, sg_ = torch.cos(al), torch.cos(be), torch.cos(ga), torch.sin(ga)
    zero = torch.zeros_like(a)
    v1 = torch.stack([a, zero, zero], -1)
    v2 = torch.stack([b * cg, b * sg_, zero], -1)
    cx = c * cb
    cy = c * (ca - cb * cg) / sg_.clamp(min=1e-3)
    cz = torch.sqrt((c ** 2 - cx ** 2 - cy ** 2).clamp(min=1e-2))
    v3 = torch.stack([cx, cy, cz], -1)
    return torch.stack([v1, v2, v3], 1)
```

Then every site is connected to every symmetry copy of every site within 6 Å:

[`denoiser.py:42-61`](../src/model/symmcd/denoiser.py#L42-L61)
```python
@torch.no_grad()
def build_edges(frac, active, sg, lat, R_all, T_all, n_ops, cutoff: float):
    B, K, _ = frac.shape
    O = int(n_ops[sg].max().item())
    R = R_all[sg, :O]                                    # B,O,3,3
    T = T_all[sg, :O]                                    # B,O,3
    img = torch.einsum("boxy,bky->boky", R, frac) + T[:, :, None, :]   # B,O,K(j),3
    d = wrap_half(img[:, :, None, :, :] - frac[:, None, :, None, :])   # B,O,K(i),K(j),3
    cart = torch.einsum("boijx,bxy->boijy", d, lat)
    dist = cart.norm(dim=-1)                             # B,O,K,K
    op_ok = torch.arange(O, device=frac.device)[None, :] < n_ops[sg][:, None]
    eye = torch.eye(K, dtype=torch.bool, device=frac.device)
    valid = (op_ok[:, :, None, None] & active[:, None, :, None] & active[:, None, None, :]
             & (dist < cutoff) & ~((dist < 1e-4) & eye[None, None]))
    b, o, i, j = valid.nonzero(as_tuple=True)
    return b * K + i, b * K + j, d[b, o, i, j], dist[b, o, i, j], b
```

| Line | Step | LiCoO₂ |
|---|---|---|
| 52 | Apply all 36 symmetry operations of R-3m to every site | Li, Co and O copies throughout the cell |
| 53 | Displacement from each site to each copy, wrapped across cell boundaries | – |
| 54–55 | Convert to Å with the cell matrix | e.g. Co to O ≈ 1.9 Å, Li to O ≈ 2.1 Å |
| 58–59 | Keep pairs within 6 Å; skip empty slots and each atom's own position | the real neighbour shells of Li, Co and O |

The network then exchanges messages along these edges, using the distances and relative positions, which don't change if the crystal is rotated.

---

## 11. Generating a crystal

At generation time, `SymmCD.sample()` ([`model.py:148`](../src/model/symmcd/model.py#L148)) creates a crystal from nothing:

1. **Choose a space group** from the condition (e.g. Li, 3.6 V, 150 mAh/g), e.g. 166.
2. **Start from pure noise:** all 24 slots hidden, random positions, random cell shape (within the crystal system's rules).
3. **Step from t = 1 to t = 0** (500 steps). At each step:
   - the network predicts what to remove
   - positions and cell move a little toward a clean crystal, always kept on their allowed subspaces
   - some hidden slots are revealed as an element (or as "empty") plus a Wyckoff position valid for that space group
   - a newly revealed atom is snapped onto its site with `_place()`

The output is a symmetric form again, as a plain dictionary:

```python
{"sg": 166,
 "params": [2.85, 2.85, 14.2, 90.0, 90.0, 120.0],   # a, b, c, α, β, γ
 "species": [3, 27, 8],                            # atomic numbers (empty slots removed)
 "frac": [[0, 0, 0], [0, 0, 0.5], [0.333, 0.667, 0.905]],
 "wyckoff": [t_3a, t_3b, t_6c]}
```
(Illustrative values for a LiCoO₂-like output.)

---

## 12. Back to a full crystal (decoding)

The symmetric form is expanded back into every atom of the cell.

[`src/model/symmcd/io.py:59-69`](../src/model/symmcd/io.py#L59-L69)
```python
def decode(sample: dict, max_atoms: int = 200):
    """Sampler dict -> pymatgen Structure, or None if empty / too large / degenerate."""
    if len(sample["species"]) == 0:
        return None
    try:
        s = to_structure(sample["sg"], sample["params"], sample["species"], sample["frac"])
    except Exception:
        return None
    if len(s) == 0 or len(s) > max_atoms or not np.isfinite(s.lattice.volume) or s.lattice.volume < 1.0:
        return None
    return s
```

[`src/model/symmcd/symmetry.py:234-249`](../src/model/symmcd/symmetry.py#L234-L249)
```python
def expand(sg: int, params: np.ndarray, species, frac, tol: float = 1e-3):
    """Asymmetric unit -> (lattice matrix, frac coords, atomic numbers) of the full cell."""
    lat = params_to_matrix(constrain_params(params, sg))
    all_f, all_z = [], []
    for z, x in zip(species, frac):
        for p in orbit(np.mod(np.asarray(x, float), 1.0), sg, tol):
            all_f.append(p)
            all_z.append(int(z))
    return lat, np.array(all_f).reshape(-1, 3), np.array(all_z, dtype=int)


def to_structure(sg: int, params, species, frac, tol: float = 1e-3):
    from pymatgen.core import Lattice, Structure

    lat, f, z = expand(sg, params, species, frac, tol)
    return Structure(Lattice(lat), z.tolist(), f)
```

| Step | LiCoO₂-like output |
|---|---|
| Apply the cell-shape rules, build the cell matrix | hexagonal cell, a = b, γ = 120° |
| Copy each site with `orbit()` | Li → 3 atoms, Co → 3 atoms, O → 6 atoms |
| Build a pymatgen `Structure` | 12 atoms, exactly R-3m symmetric |

Samples with no atoms, more than 200 atoms, or an invalid cell are discarded (`None`).

---

## 13. Screening and the CIF output

Each decoded crystal goes through the screening pipeline in [`src/infer/screen.py`](../src/infer/screen.py) as a pymatgen `Structure`:

| Step | Code | What happens to the crystal |
|---|---|---|
| Tier 1 | `tier1()` ([`screen.py:25`](../src/infer/screen.py#L25)) | atoms ≥ 0.5 Å apart, charge balanced, contains the requested ion |
| Unique | `unique_mask()` ([`screen.py:37`](../src/infer/screen.py#L37)) | compared with the other samples by pymatgen StructureMatcher |
| Novel | `NoveltyIndex.is_novel()` ([`screen.py:67`](../src/infer/screen.py#L67)) | compared with known crystals of the same formula, rebuilt with `structure_from_row()` |
| Relax | `src/infer/mlip.py` `relax()` | converted to an ASE `Atoms` object, relaxed with the machine-learned potential, converted back |
| Stability | `src/infer/hull.py` `e_above_hull()` | energy placed on the LeMat convex hull |
| Charged state | `src/infer/delith.py` | Li atoms removed in the lowest-electrostatic-energy arrangements, then relaxed again |
| Battery numbers | `src/utils/chem.py` | voltage, capacity, volume change |
| Ion path | `src/infer/softbv.py` `path_dimension()` | grid map of the structure → 1D, 2D or 3D Li path |
| Ranking | `src/infer/rank.py` | sorted by voltage match, then stability |

The top crystals are written as CIF files:

[`src/infer/generate.py:92-101`](../src/infer/generate.py#L92-L101)
```python
def write_outputs(result: dict, out_dir: Path) -> list[str]:
    from pymatgen.io.cif import CifWriter
    ...
        cif = str(CifWriter(s, symprec=0.1))
        (out_dir / f"rank{i}_{s.composition.reduced_formula}.cif").write_text(cif, encoding="utf-8")
```

`CifWriter(..., symprec=0.1)` writes the CIF with its space group and symmetry-unique sites, so the file is itself a compact symmetric description that any crystallography program can open.

**Final form:** `outputs/<request_id>/rank1_LiCoO2.cif` (for a LiCoO₂-like result), plus `report.csv` with its stability, voltage, capacity, volume change and ion-path dimension.

---

## 14. Summary of the representations

| Where | Representation | LiCoO₂ | Code |
|---|---|---|---|
| Raw data | Cartesian positions + element names | 12 atoms | LeMat record / Energy-GNoME CIF |
| Cleaning | pymatgen `Structure` | 12 atoms | `lemat.py` `raw_to_structure()` |
| Standardized | primitive Niggli `Structure` | 4 atoms, space group 166 | `clean.py` `standardize()` |
| Storage | three lists in parquet | lattice[9], frac[12], numbers[4] | `chem.py` `structure_to_arrays()` |
| Symmetric form | space group + cell + representative sites + Wyckoff tokens | 3 sites (3a, 3b, 6c) | `symmetry.py` `featurize()` |
| Model input | padded tensors | 24 slots, 6 lattice numbers | `dataset.py` `CrystalDataset` |
| Training | the same tensors, corrupted | symmetric even when noisy | `model.py` `loss()` |
| Network | graph of sites and their symmetry copies within 6 Å | real neighbour distances | `denoiser.py` `build_edges()` |
| Generated | symmetric form | space group + cell + sites | `model.py` `sample()` |
| Decoded | pymatgen `Structure` | 12 atoms, exactly symmetric | `io.py` `decode()`, `symmetry.py` `to_structure()` |
| Screened | pymatgen `Structure` / ASE `Atoms` | relaxed, charged state, path map | `src/infer/` |
| Output | CIF file | `rank1_LiCoO2.cif` | `generate.py` `write_outputs()` |

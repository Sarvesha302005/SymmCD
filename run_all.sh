#!/usr/bin/env bash
# One file, the whole project: setup -> checks -> download -> data prep -> MLIP install
#                              -> training (A, B) -> evaluation -> generation (CIFs).
#
#   bash run_all.sh                                   # Li, 3.6 V, 150 mAh/g
#   ION=Na VOLTAGE=3.0 CAPACITY=120 bash run_all.sh   # another request
#
# Safe to rerun: finished pipeline stages are skipped (cached), so after a crash or a
# stopped machine just run it again. Run it inside tmux/nohup on a cloud machine:
#   tmux new -s cathode   then   bash run_all.sh      (detach Ctrl-b d, reattach: tmux attach -t cathode)
#
# Settings (environment variables, all optional):
#   ION, VOLTAGE, CAPACITY   the generation request            (default Li, 3.6, 150)
#   N, TOP_K                 samples drawn / CIFs returned       (default 1000, 5)
#   WORKERS                  CPU workers for data preparation    (default: all cores)
#   TORCH_INDEX              PyTorch wheel index for CUDA        (default cu121; "cpu" for CPU-only)
#   MLIP                     force an MLIP instead of the energy-check choice (mace_mp, orb_conserv_inf, ...)
#   EXTRA                    extra pipeline overrides, e.g. EXTRA="model.hidden=512 train.a.batch_size=32"
#   SKIP_SETUP=1             don't create the venv / install packages
#   SKIP_CHECKS=1            don't run pytest and the smoke test first
#   HF_HOME                  where the Hugging Face cache goes (~12 GB; deletable after download)
#   SMOKE=1                  whole script on tiny in-repo fixtures (no download, toy MLIP, CPU): tests the wiring
set -euo pipefail

cd "$(dirname "$0")"
ION="${ION:-Li}"; VOLTAGE="${VOLTAGE:-3.6}"; CAPACITY="${CAPACITY:-150}"
N="${N:-1000}"; TOP_K="${TOP_K:-5}"
WORKERS="${WORKERS:-$(nproc 2>/dev/null || echo 8)}"
TORCH_INDEX="${TORCH_INDEX:-cu121}"
EXTRA="${EXTRA:-}"
SMOKE="${SMOKE:-0}"
PF=""; if [[ "$SMOKE" == "1" ]]; then PF="--smoke"; fi   # passed to run_pipeline.py and generate.py
mkdir -p reports
LOG="reports/run_all.log"
exec > >(tee -a "$LOG") 2>&1

step() { echo; echo "=================================================================="; echo "[$(date '+%F %T')] $*"; echo "=================================================================="; }

# ------------------------------------------------------------------ 0. environment
if [[ "${SKIP_SETUP:-0}" != "1" ]]; then
  step "0/6 setup: virtual environment and packages"
  if [[ ! -d .venv ]]; then
    PY="$(command -v python3 || command -v python)"
    "$PY" -c 'import sys; assert sys.version_info >= (3, 10), "Python >= 3.10 required"'
    "$PY" -m venv .venv
  fi
fi
if [[ -f .venv/bin/activate ]]; then source .venv/bin/activate
elif [[ -f .venv/Scripts/activate ]]; then source .venv/Scripts/activate      # Windows Git Bash
fi
if [[ "${SKIP_SETUP:-0}" != "1" ]]; then
  python -m pip install --upgrade pip -q
  if ! python -c "import torch" 2>/dev/null; then
    python -m pip install torch --index-url "https://download.pytorch.org/whl/${TORCH_INDEX}"
  fi
  python -m pip install -r requirements.txt -q
fi
python - <<'EOF'
import torch
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU (training will be very slow)")
EOF

# ------------------------------------------------------------------ 1. checks
if [[ "${SKIP_CHECKS:-0}" != "1" ]]; then
  step "1/6 checks: unit tests and smoke run (fixtures, CPU, no network)"
  python -m pytest -q
  python run_pipeline.py --smoke
fi

# ------------------------------------------------------------------ 2. data
step "2/6 data: download -> energy_check -> clean -> merge -> voltage_mining -> label -> split -> counts"
# shellcheck disable=SC2086
python run_pipeline.py $PF data.num_workers="$WORKERS" $EXTRA --from download --to counts

# ------------------------------------------------------------------ 3. MLIP
step "3/6 MLIP for screening"
if [[ "$SMOKE" == "1" ]]; then MLIP="toy"; fi
if [[ -z "${MLIP:-}" ]]; then
  MLIP="$(python -c "import json; print(json.load(open('reports/energy_check.json'))['decisions']['mlip_choice'])")"
fi
echo "MLIP: $MLIP (from reports/energy_check.md unless MLIP was set)"
case "$MLIP" in
  toy)                           PKG="";              MOD="ase" ;;
  mace_mp|mace_omat)            PKG="mace-torch";    MOD="mace" ;;
  orb_conserv_inf|orb_direct_20) PKG="orb-models";    MOD="orb_models" ;;
  uma)                           PKG="fairchem-core"; MOD="fairchem"
                                 echo "note: UMA weights are gated on Hugging Face; run 'huggingface-cli login' first." ;;
  *) echo "unknown MLIP '$MLIP'"; exit 1 ;;
esac
if [[ -n "$PKG" ]] && ! python -c "import $MOD" 2>/dev/null; then python -m pip install "$PKG"; fi
MLIP_OVERRIDE="infer.mlip.name=$MLIP"

# ------------------------------------------------------------------ 4. training
step "4/6 training: Regime A (pretrain) -> Regime B (fine-tune)"
echo "note: an interrupted training run restarts that stage from step 0 (no mid-run resume yet)."
# shellcheck disable=SC2086
python run_pipeline.py $PF $EXTRA $MLIP_OVERRIDE --from train_a --to train_b

# ------------------------------------------------------------------ 5. evaluation
step "5/6 evaluation: gate + held-out requests vs unconditional baseline"
# shellcheck disable=SC2086
python run_pipeline.py $PF $EXTRA $MLIP_OVERRIDE --only evaluate

# ------------------------------------------------------------------ 6. generation
step "6/6 generation: ion=$ION voltage=$VOLTAGE V capacity=$CAPACITY mAh/g (n=$N, top-$TOP_K)"
# shellcheck disable=SC2086
python generate.py --ion "$ION" --voltage "$VOLTAGE" --capacity "$CAPACITY" --n "$N" --top-k "$TOP_K" $PF \
  $EXTRA $MLIP_OVERRIDE

step "done"
echo "reports:      reports/  (counts.md, voltage_mining.md, energy_check.md, eval.md)"
echo "checkpoints:  ckpt/symmcd_A.pt, ckpt/symmcd_B.pt"
echo "CIFs:         outputs/  (newest folder)"
echo "full log:     $LOG"

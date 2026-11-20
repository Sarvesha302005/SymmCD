import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(FIX))
warnings.filterwarnings("ignore")


@pytest.fixture(scope="session")
def cfg():
    from src.utils.config import load_config

    return load_config(ROOT / "configs" / "default.yaml")


@pytest.fixture(scope="session")
def smoke_cfg():
    from src.utils.config import load_config

    return load_config(ROOT / "configs" / "smoke.yaml")


@pytest.fixture(scope="session")
def structs():
    from build_fixtures import layered, olivine, rocksalt, spinel

    return {
        "LiCoO2": layered(2.82, 14.05, "Li", "Co"),
        "CoO2": layered(2.82, 13.6, None, "Co"),
        "LiFePO4": olivine(10.33, 6.01, 4.69, "Li"),
        "FePO4": olivine(9.82, 5.79, 4.79, None),
        "LiMn2O4": spinel(8.24, "Li"),
        "MgO": rocksalt(4.21, "Mg", "O"),
    }

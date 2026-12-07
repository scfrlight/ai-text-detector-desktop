import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("AITD_HOME", str(ROOT / ".pytest_cache" / "aitd_home"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

FIX = ROOT / "tests" / "fixtures"


def _load(name: str) -> str:
    lines = (FIX / name).read_text(encoding="utf-8").splitlines()
    return "\n".join(l for l in lines if not l.startswith("# Source:")).strip()


@pytest.fixture(scope="session")
def human_sk() -> str:
    return _load("human_sk_wiki.txt")


@pytest.fixture(scope="session")
def human_en() -> str:
    return _load("human_en_hc3.txt")


@pytest.fixture(scope="session")
def ai_en() -> str:
    return _load("ai_en_hc3.txt")


@pytest.fixture(scope="session")
def ai_sk() -> str:
    return _load("ai_sk_generated.txt")

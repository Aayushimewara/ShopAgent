import os
import shutil
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    """Every test runs on its own copy of store.db."""
    dst = tmp_path / "store.db"
    shutil.copy(os.path.join(ROOT, "store.db"), dst)
    monkeypatch.setenv("SHOPPING_DB_PATH", str(dst))
    return str(dst)

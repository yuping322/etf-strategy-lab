"""Verify data_legacy scripts expose --engine qdata delegation cleanly."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_data_legacy_scripts_expose_qdata_engine():
    for name in (
        "fetch_orthogonal_datasets_tushare.py",
        "build_historical_pit_bundle.py",
    ):
        res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "data_legacy" / name), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"{name} --help failed: {res.stderr}"
        assert "--engine" in res.stdout
        assert "qdata" in res.stdout



def test_v2_engine_precedence_and_optional_install(monkeypatch):
    from types import SimpleNamespace

    import pytest

    monkeypatch.syspath_prepend(str(REPO_ROOT / "data_legacy"))
    from qdata_engine import resolve_engine

    monkeypatch.setenv("ETF_LAB_DATA_ENGINE", "legacy")
    assert resolve_engine(None) == "legacy"
    monkeypatch.setenv("ETF_LAB_DATA_ENGINE", "bad")
    with pytest.raises(ValueError):
        resolve_engine(None)
    monkeypatch.setitem(sys.modules, "qdata", SimpleNamespace(__version__="1.0.1"))
    assert resolve_engine("auto") == "legacy"
    with pytest.raises(RuntimeError, match="qdata v2"):
        resolve_engine("qdata")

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

"""Unit tests for the transitional Tushare orthogonal dataset script."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_tushare_script():
    script_path = REPO_ROOT / "data_legacy" / "fetch_orthogonal_datasets_tushare.py"
    spec = importlib.util.spec_from_file_location("fetch_orthogonal_datasets_tushare", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bs_iv_solver_recovers_exact_sigma() -> None:
    mod = _load_tushare_script()
    s, k, t, r, true_sigma = 4.0, 4.05, 30.0 / 365.0, 0.02, 0.24
    c_px = mod._bs_price(s, k, t, r, true_sigma, True)
    p_px = mod._bs_price(s, k, t, r, true_sigma, False)
    assert mod.solve_bs_iv(c_px, s, k, t, r, True) == pytest.approx(true_sigma, abs=1e-4)
    assert mod.solve_bs_iv(p_px, s, k, t, r, False) == pytest.approx(true_sigma, abs=1e-4)


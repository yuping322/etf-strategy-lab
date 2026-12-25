"""Unit tests for the 4-gate stress suite and expanded 50-ETF pool."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from etf_strategy_admission.data.fetchers.base import resolve_catalog_entries

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_stress_module():
    spec = importlib.util.spec_from_file_location(
        "run_stress_suite", REPO_ROOT / "research" / "run_stress_suite.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_stress_expanded_50etf_pool_resolves_against_catalog() -> None:
    entries, _plan, _catalog = resolve_catalog_entries(
        REPO_ROOT / "config/universe_memberships.yaml",
        REPO_ROOT / "config/instrument_catalog.yaml",
        ["stress_expanded_50etf_pool"],
    )
    assert len(entries) == 50
    for code in ("588000.SH", "511090.SH", "512690.SH", "513130.SH", "510880.SH"):
        assert code in entries


def test_stress_suite_combine_and_block_bootstrap() -> None:
    mod = _load_stress_module()
    rng = np.random.default_rng(7)
    dates = pd.date_range("2020-01-02", periods=500, freq="B")
    r1 = pd.Series(rng.normal(0.0003, 0.006, len(dates)), index=dates)
    r2 = pd.Series(rng.normal(0.00025, 0.005, len(dates)), index=dates)
    nav_map = {"s1": (1.0 + r1).cumprod(), "s2": (1.0 + r2).cumprod()}
    res = mod.combine_strategy_navs(nav_map, {"s1": 0.5, "s2": 0.5})
    assert res["full"]["n"] >= 490
    bs = res["bootstrap_1000"]
    assert bs["n_trials"] == 1000
    assert bs["mdd_p99"] <= bs["mdd_p95"] <= bs["mdd_p50"] <= 0.0


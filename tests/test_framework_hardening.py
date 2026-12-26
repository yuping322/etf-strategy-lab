"""Framework-level adversarial regression tests across research & overlay modules."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from etf_strategy_lab.core_guards import (
    atomic_write_text,
    ensure_unique_columns,
    normalize_time_series,
    optional_finite_float,
)
from etf_strategy_lab.overlays.overlays_v4 import (
    compute_capped_hrp_meta_weights,
    compute_pca_absorption_hysteresis_scale,
)
from research.jk2bt.normalize_jk2bt_source_signals import normalize_export
from research.run_stress_suite import (
    block_bootstrap_tail_risk,
    combine_strategy_navs,
    compute_window_metrics,
)
from research.select_orthogonal_core_group import (
    _extract_daily_weights,
    compute_left_tail_corr,
    compute_regression_r_squared,
    select_orthogonal_groups,
)
from research.summarize_combo_horse_race import _opt_finite_float
from research.summarize_paper_combos import compute_nav_metrics


def test_summarize_paper_combos_deduplicates_dates_and_sanitizes_nan_turnover() -> None:
    dates = pd.bdate_range("2022-01-03", periods=4)
    s_dup = pd.Series(
        [1.0, 1.02, 1.05, 1.03, 1.08],
        index=[dates[0], dates[1], dates[1], dates[2], dates[3]],
    )
    m = compute_nav_metrics(s_dup, ann_turnover=float("nan"))
    assert m["days"] == 4
    assert m["ann_turnover"] is None
    json.dumps(m, allow_nan=False)


def test_run_stress_suite_handles_unsorted_nav_inf_returns_and_iso_week_year() -> None:
    dates = pd.bdate_range("2024-12-20", periods=30)
    vals = np.linspace(1.0, 1.15, len(dates))
    s_sorted = pd.Series(vals, index=dates)
    s_unsorted = s_sorted.sample(frac=1.0, random_state=5)

    m_sorted = compute_window_metrics(s_sorted, "2024-12-20", "2025-01-31")
    m_unsorted = compute_window_metrics(s_unsorted, "2024-12-20", "2025-01-31")
    assert m_sorted == m_unsorted
    json.dumps(m_unsorted, allow_nan=False)

    # Inf and -100% wipeout returns in block bootstrap must still yield strict finite JSON
    rng = np.random.default_rng(17)
    r = pd.Series(rng.normal(0.0005, 0.01, 80), index=pd.bdate_range("2023-01-02", periods=80))
    r.iloc[5] = float("inf")
    r.iloc[10] = -1.0
    bb = block_bootstrap_tail_risk(r, n_trials=20, block_size=10, seed=7)
    json.dumps(bb, allow_nan=False)
    assert -1.0 <= bb["mdd_p99"] <= 0.0

    # Weekly rebalance across Dec 29-31 / Jan 1-3 ISO week-year boundary must succeed cleanly
    comb = combine_strategy_navs(
        {"a": s_sorted, "b": s_sorted * 0.99 + 0.01},
        {"a": 0.5, "b": 0.5},
        rebalance_freq="W",
    )
    assert comb["full"]["n"] > 0


def test_duplicate_columns_rejected_across_overlays_and_selector() -> None:
    dates = pd.bdate_range("2023-01-02", periods=60)
    dup_df = pd.DataFrame(
        np.random.default_rng(3).normal(0.0005, 0.01, (60, 2)),
        index=dates,
        columns=["dup", "dup"],
    )
    with pytest.raises(ValueError, match="duplicate columns"):
        ensure_unique_columns(dup_df)
    with pytest.raises(ValueError, match="duplicate columns"):
        compute_capped_hrp_meta_weights(dup_df, method="inv_corr")
    with pytest.raises(ValueError, match="duplicate columns"):
        compute_pca_absorption_hysteresis_scale(dup_df)
    with pytest.raises(ValueError, match="duplicate columns"):
        select_orthogonal_groups(dup_df, target_sizes=(2,))


def test_overweight_holdings_normalized_and_bool_rejected_in_horse_race() -> None:
    df_over = pd.DataFrame(
        [
            {"trade_date": "2024-01-02", "security_code": "518880.SH", "weight": 0.6},
            {"trade_date": "2024-01-02", "security_code": "511010.SH", "weight": 0.6},
        ]
    )
    mat = _extract_daily_weights(df_over)
    assert float(mat.sum(axis=1).iloc[0]) == pytest.approx(1.0)

    assert _opt_finite_float(True) is None
    assert _opt_finite_float(False) is None
    assert optional_finite_float(True) is None
    assert optional_finite_float(float("inf")) is None
    assert optional_finite_float(1.25) == pytest.approx(1.25)

    s = normalize_time_series(
        pd.Series([1.0, float("inf"), -0.5, 2.0], index=pd.bdate_range("2024-01-02", periods=4)),
        positive_only=True,
    )
    assert list(s.to_numpy()) == [1.0, 2.0]


def test_combine_strategy_navs_rejects_empty_weights_and_dedups_mismatched_dates() -> None:
    d = pd.bdate_range("2024-01-02", periods=25)
    s_a = pd.Series(np.linspace(1.0, 1.1, 25), index=d)
    # Introduce duplicate timestamp only in strategy B
    s_b = pd.concat([s_a, pd.Series([1.05], index=[d[5]])])
    comb = combine_strategy_navs({"a": s_a, "b": s_b}, {"a": 0.5, "b": 0.5})
    assert comb["full"]["n"] == 24
    with pytest.raises(ValueError, match="positive matching weight"):
        combine_strategy_navs({"a": s_a}, {"missing": 1.0})


def test_selector_left_tail_and_r2_strip_inf_cleanly() -> None:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2023-01-02", periods=80)
    a = pd.Series(rng.normal(0.0, 0.01, 80), index=dates)
    b = pd.Series(0.5 * a.to_numpy() + rng.normal(0.0, 0.005, 80), index=dates)
    a.iloc[3] = float("inf")
    b.iloc[7] = float("-inf")

    lt_corr = compute_left_tail_corr(a, b)
    r2 = compute_regression_r_squared(a, pd.DataFrame({"b": b}))
    assert np.isfinite(lt_corr)
    assert np.isfinite(r2)
    assert 0.0 <= r2 <= 1.0


def test_normalize_export_rejects_bool_target_value_and_nonfinite_capital(tmp_path: Path) -> None:
    src = tmp_path / "export.json"
    src.write_text(
        json.dumps(
            {
                "execution_status": "PASS",
                "captures": [
                    {"as_of": "2024-01-02", "security": "518880.XSHG", "target_value": True},
                    {"as_of": "2024-01-02", "security": "511010.XSHG", "target_value": 500_000.0},
                ],
            },
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    df = normalize_export(src, initial_capital=1_000_000.0)
    assert list(df["security_code"]) == ["511010.SH"]
    assert float(df["target_weight"].iloc[0]) == pytest.approx(0.5)

    with pytest.raises(ValueError, match="initial_capital"):
        normalize_export(src, initial_capital=float("nan"))
    with pytest.raises(ValueError, match="initial_capital"):
        normalize_export(src, initial_capital=True)


def test_atomic_write_text_replaces_existing_file_cleanly(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "report.json"
    atomic_write_text(target, '{"v": 1}\n')
    assert target.read_text(encoding="utf-8") == '{"v": 1}\n'
    atomic_write_text(target, '{"v": 2, "cn": "测试"}\n')
    assert target.read_text(encoding="utf-8") == '{"v": 2, "cn": "测试"}\n'
    # No stray temp files left behind
    assert [p.name for p in target.parent.iterdir()] == ["report.json"]

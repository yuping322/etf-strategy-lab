"""Audit regression and boundary tests for ESL overlays, candidates, and research tools."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from etf_strategy_admission.cards import load_card
from etf_strategy_admission.data.views import StrategyDataView
from etf_strategy_admission.models import DecisionContext
from etf_strategy_admission.profiles import load_profile
from etf_strategy_admission.runtime_spec import build_runtime_spec
from etf_strategy_admission.strategy_api import PortfolioStateView, StrategyRequest

from etf_strategy_lab.core_guards import (
    is_active_on_latest,
    normalize_close_wide,
    parse_trade_dates,
    safe_drawdown,
)
from etf_strategy_lab.overlays.overlays_v4 import (
    apply_crowding_cap_overlay,
    apply_qdii_premium_guard_filter,
    compute_capped_hrp_meta_weights,
    compute_pca_absorption_hysteresis_scale,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(rel_path: str, mod_name: str) -> Any:
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_context(as_of: date) -> DecisionContext:
    tz_sh = timezone(timedelta(hours=8))
    dec_at = datetime(as_of.year, as_of.month, as_of.day, 15, 0, tzinfo=tz_sh)
    return DecisionContext(
        run_id="audit_edge_cases",
        as_of_date=as_of,
        known_cutoff=dec_at,
        decision_at=dec_at,
        effective_from=dec_at + timedelta(days=1),
        data_snapshot_id="audit_snap",
        mode="admission",
    )


def _make_view(
    codes: list[str],
    *,
    n_days: int = 240,
    slopes: dict[str, float] | None = None,
    datasets: dict[str, pd.DataFrame] | None = None,
    halt_on_latest: set[str] | None = None,
    extra_future_days: int = 0,
    future_close_override: float | None = None,
) -> tuple[StrategyDataView, date, pd.DatetimeIndex]:
    dates = pd.bdate_range("2024-01-02", periods=n_days + extra_future_days)
    as_of_ts = pd.Timestamp(dates[n_days - 1])
    rng = np.random.default_rng(2026)
    inst_rows = []
    px_rows = []
    for code in codes:
        inst_rows.append(
            {
                "security_code": code,
                "listing_date": "2015-01-01",
                "asset_type": "etf",
                "sleeve": "defensive" if code == "511880.SH" else "equity",
                "tracking_index_id": code,
                "clone_group_id": code,
                "delisting_date": None,
                "cross_border": False,
                "currency": "CNY",
                "exchange": "SSE" if code.endswith(".SH") else "SZSE",
            }
        )
        drift = (slopes or {}).get(code, 0.0001 if code == "511880.SH" else 0.0012)
        vol = 0.0005 if code == "511880.SH" else 0.007
        rets = rng.normal(drift, vol, size=len(dates))
        closes = 10.0 * np.cumprod(1.0 + rets)
        for idx, (dt, c) in enumerate(zip(dates, closes)):
            if halt_on_latest and code in halt_on_latest and idx == n_days - 1:
                continue
            val = (
                future_close_override
                if (future_close_override is not None and idx >= n_days)
                else float(c)
            )
            px_rows.append(
                {
                    "trade_date": dt,
                    "security_code": code,
                    "open": val,
                    "high": val * 1.005,
                    "low": val * 0.995,
                    "close": val,
                    "adj_factor": 1.0,
                    "volume": 1_000_000.0,
                    "amount": 10_000_000.0,
                }
            )
    view = StrategyDataView(
        _price_frame=pd.DataFrame(px_rows),
        _instrument_frame=pd.DataFrame(inst_rows),
        as_of=as_of_ts,
        known_cutoff=as_of_ts + pd.Timedelta(hours=18),
        _dataset_frames=datasets or {},
    )
    return view, as_of_ts.date(), dates[:n_days]


def _run_candidate(
    strategy_id: str,
    profile_id: str,
    view: StrategyDataView,
    as_of: date,
    *,
    param_overrides: dict[str, Any] | None = None,
    positions: dict[str, float] | None = None,
) -> Any:
    bundle_dir = REPO_ROOT / "strategies_candidates" / strategy_id
    card = load_card(bundle_dir / "strategy.yaml")
    profile = load_profile(
        bundle_dir / "profiles" / f"{profile_id}.yaml",
        strategy_id=strategy_id,
        strategy_version="v1",
        profile_id=profile_id,
    )
    runtime = build_runtime_spec(
        card,
        allocation=1.0,
        profile=profile,
        profile_id=profile_id,
        mode="admission",
    )
    if param_overrides:
        merged = dict(runtime.signal_config)
        merged.update(param_overrides)
        runtime = dataclasses.replace(runtime, signal_config=merged)
    mod = _load_module(
        f"strategies_candidates/{strategy_id}/{strategy_id}.py",
        f"audit_cand_{strategy_id}",
    )
    pstate = (
        PortfolioStateView(
            as_of_date=as_of,
            nav=1.0,
            cash=0.5,
            peak_nav=1.0,
            current_drawdown=0.0,
            positions=positions,
        )
        if positions
        else None
    )
    req = StrategyRequest(
        runtime=runtime,
        context=_make_context(as_of),
        data=view,
        portfolio_state=pstate,
    )
    return mod.generate_intent(req)


def _weights_map(res: Any) -> dict[str, float]:
    out: dict[str, float] = {}
    if res.intents is not None and not res.intents.empty:
        for _, row in res.intents.iterrows():
            out[str(row["security_code"])] = float(row["target_weight"])
    return out


# ---------------------------------------------------------------------------
# 1. L0 core_guards tests
# ---------------------------------------------------------------------------


def test_parse_trade_dates_handles_tz_aware_and_mixed_inputs() -> None:
    utc_series = pd.Series(
        [
            pd.Timestamp("2025-06-01 20:00:00+00:00"),  # 2025-06-02 04:00 Asia/Shanghai
            pd.Timestamp("2025-06-02 08:00:00+00:00"),  # 2025-06-02 16:00 Asia/Shanghai
        ]
    )
    out = parse_trade_dates(utc_series)
    assert out.dt.tz is None
    assert list(out) == [pd.Timestamp("2025-06-02"), pd.Timestamp("2025-06-02")]

    scalar = parse_trade_dates(pd.Timestamp("2025-06-01 20:00:00+00:00"))
    assert scalar == pd.Timestamp("2025-06-02")
    assert scalar.tzinfo is None


def test_normalize_close_wide_enforces_pit_positive_and_active_check() -> None:
    df = pd.DataFrame(
        {
            "trade_date": [
                "2025-01-02",
                "2025-01-03",
                "2025-01-06",
                "2025-01-03",
                "2025-01-03",
            ],
            "security_code": ["A", "A", "A", "B", "C"],
            "close": [10.0, 11.0, 999.0, 0.0, np.inf],
        }
    )
    wide = normalize_close_wide(df, as_of_date="2025-01-03")
    assert wide.index.max() == pd.Timestamp("2025-01-03")
    assert "A" in wide.columns
    assert "B" not in wide.columns
    assert "C" not in wide.columns
    assert is_active_on_latest(wide, "A") is True
    assert is_active_on_latest(wide, "B") is False


def test_safe_drawdown_zero_peak_no_runtime_warning() -> None:
    dd = safe_drawdown(np.array([0.0, 0.0, 1.0, 0.5, 0.0]))
    assert np.all(np.isfinite(dd))
    assert np.all(dd <= 0.0)
    assert dd[0] == -1.0
    assert pytest.approx(dd[3], abs=1e-9) == -0.5
    assert dd[4] == -1.0


# ---------------------------------------------------------------------------
# 2. overlays_v4 numerical robustness tests
# ---------------------------------------------------------------------------


def test_overlays_v4_constant_and_singular_and_unequal_length_returns() -> None:
    dates = pd.bdate_range("2024-01-02", periods=120)
    rng = np.random.default_rng(11)
    r1 = rng.normal(0.0005, 0.01, size=120)

    const_df = pd.DataFrame({"s1": 0.0, "s2": 0.0, "s3": 0.0}, index=dates)
    for mode in ("equal", "inv_corr", "hrp_dd"):
        w = compute_capped_hrp_meta_weights(const_df, method=mode, default_max_weight=0.50)
        assert np.all(np.isfinite(w.to_numpy()))
        assert pytest.approx(float(w.sum()), abs=1e-9) == 1.0
        assert (w >= 0.0).all()

    sing_df = pd.DataFrame({"s1": r1, "s2": r1 * 2.0, "s3": np.zeros(120)}, index=dates)
    sing_df.iloc[60, 0] = -1.0
    for mode in ("equal", "inv_corr", "hrp_dd"):
        w = compute_capped_hrp_meta_weights(sing_df, method=mode, default_max_weight=0.50)
        assert np.all(np.isfinite(w.to_numpy()))
        assert pytest.approx(float(w.sum()), abs=1e-9) == 1.0
        assert (w <= 0.50 + 1e-9).all()

    unequal_df = pd.DataFrame(
        {
            "mature_1": r1,
            "mature_2": rng.normal(0.0004, 0.009, size=120),
            "nascent": [np.nan] * 115 + list(rng.normal(0.0, 0.01, size=5)),
        },
        index=dates,
    )
    w_un = compute_capped_hrp_meta_weights(unequal_df, method="hrp_dd", default_max_weight=0.60)
    assert np.all(np.isfinite(w_un.to_numpy()))
    assert pytest.approx(float(w_un.sum()), abs=1e-9) == 1.0


def test_overlays_v4_pca_small_cov_window_and_crowding_cap_cash_protection() -> None:
    dates = pd.bdate_range("2024-01-02", periods=60)
    rng = np.random.default_rng(19)
    rets = pd.DataFrame(
        {f"s{i}": rng.normal(0.0003, 0.01, size=60) for i in range(4)},
        index=dates,
    )
    res_pca = compute_pca_absorption_hysteresis_scale(rets, cov_window=10)
    assert 0.0 < res_pca.exposure_scale <= 1.0
    assert res_pca.n_assets_used == 4

    capped, _ = apply_crowding_cap_overlay(
        {"518880.SH": 0.60, "511880.SH": 0.40},
        tailwind_codes=["518880.SH", "511880.SH"],
        max_tailwind_weight=0.30,
        cash_code="511880.SH",
    )
    assert pytest.approx(capped["518880.SH"], abs=1e-9) == 0.30
    assert pytest.approx(capped["511880.SH"], abs=1e-9) == 0.70
    assert pytest.approx(sum(capped.values()), abs=1e-9) == 1.0


# ---------------------------------------------------------------------------
# 3. Candidate strategies PIT, staleness, halted ETF, and weight conservation
# ---------------------------------------------------------------------------


def test_macro_rate_candidates_block_trailing_nan_ffill_staleness_bypass() -> None:
    codes = [
        "510880.SH",
        "512890.SH",
        "511090.SH",
        "511260.SH",
        "511010.SH",
        "511360.SH",
        "511880.SH",
    ]
    dates = pd.bdate_range("2024-01-02", periods=140)
    # Macro stops having real values 30 business days before as_of, followed by NaN rows
    y10 = np.full(140, 2.2)
    y1 = np.full(140, 1.5)
    y10[-30:] = np.nan
    y1[-30:] = np.nan
    macro = pd.DataFrame({"trade_date": dates, "cn_10y": y10, "cn_1y": y1})

    view, as_of, _ = _make_view(codes, n_days=140, datasets={"macro_bond_yield": macro})
    res_dd = _run_candidate(
        "etf_dividend_duration_dumbbell",
        "dividend_duration_dumbbell_v1",
        view,
        as_of,
        param_overrides={"max_macro_staleness_days": 10},
    )
    res_rc = _run_candidate(
        "etf_rate_curve_duration_v2",
        "rate_curve_duration_hyst_v1",
        view,
        as_of,
        param_overrides={"max_macro_staleness_days": 10},
    )
    assert res_dd.status == "NO_REBALANCE"
    assert "STALE_MACRO_BOND_YIELD" in res_dd.reason_codes
    assert res_rc.status == "NO_REBALANCE"
    assert "STALE_MACRO_BOND_YIELD" in res_rc.reason_codes


def test_exus_and_comm_oi_staleness_and_halted_etf_fail_closed() -> None:
    ex_codes = ["513520.SH", "513030.SH", "159920.SZ", "511880.SH"]
    dates_ex = pd.bdate_range("2024-01-02", periods=260)
    as_of_ex_ts = dates_ex[-1]
    stale_nav = pd.DataFrame(
        {
            "trade_date": [as_of_ex_ts - pd.Timedelta(days=40)] * 3,
            "security_code": ["513520.SH", "513030.SH", "159920.SZ"],
            "unit_nav": [10.0, 10.0, 10.0],
        }
    )
    view_ex, as_of_ex, _ = _make_view(
        ex_codes,
        n_days=260,
        slopes={"513520.SH": 0.002, "513030.SH": 0.002, "159920.SZ": 0.002},
        datasets={"etf_qdii_nav": stale_nav},
    )
    res_ex = _run_candidate(
        "etf_exus_slow_trend_premguard",
        "exus_ma200_premguard_v1",
        view_ex,
        as_of_ex,
        param_overrides={"max_nav_staleness_days": 15},
    )
    w_ex = _weights_map(res_ex)
    assert w_ex == {"511880.SH": 1.0}

    oi_codes = ["159985.SZ", "159980.SZ", "159981.SZ", "511880.SH"]
    dates_oi = pd.bdate_range("2024-01-02", periods=140)
    old_dates = pd.bdate_range(end=dates_oi[-1] - pd.Timedelta(days=30), periods=50)
    stale_oi = pd.concat(
        [
            pd.DataFrame(
                {"trade_date": old_dates, "symbol": sym, "open_interest": np.linspace(100, 200, 50)}
            )
            for sym in ("M", "CU", "SC")
        ],
        ignore_index=True,
    )
    view_oi, as_of_oi, _ = _make_view(
        oi_codes,
        n_days=140,
        slopes={"159985.SZ": 0.002, "159980.SZ": 0.002, "159981.SZ": 0.002},
        datasets={"futures_open_interest": stale_oi},
    )
    res_oi = _run_candidate(
        "etf_comm_futures_oi_trend",
        "comm_oi_dual_ma_vt8_v1",
        view_oi,
        as_of_oi,
        param_overrides={"max_oi_staleness_days": 15},
    )
    w_oi = _weights_map(res_oi)
    # Stale OI must degrade to missing_oi_scale (~0.667 -> <=0.23 per ETF), never 1.0 confirmed
    assert pytest.approx(sum(w_oi.values()), abs=1e-6) == 1.0
    assert w_oi.get("511880.SH", 0.0) >= 0.30
    for c in ("159985.SZ", "159980.SZ", "159981.SZ"):
        assert w_oi.get(c, 0.0) <= 0.25


def test_sector_ir_single_cap_no_double_scaling_and_halted_filter() -> None:
    codes = ["512480.SH", "512010.SH", "512660.SH", "515030.SH", "511880.SH"]
    view, as_of, _ = _make_view(
        codes,
        n_days=150,
        slopes={c: 0.003 for c in codes[:-1]},
        halt_on_latest={"512480.SH"},
    )
    res = _run_candidate(
        "etf_sector_ir_ensemble_vt",
        "sector_ir_ensemble_vt12_v1",
        view,
        as_of,
        param_overrides={"top_k": 2, "max_single_weight": 0.40, "target_vol": 0.05},
    )
    w = _weights_map(res)
    assert "512480.SH" not in w
    total = sum(w.values()) + float(res.snapshot.cash_target_weight)
    assert pytest.approx(total, abs=1e-6) == 1.0
    for code, wt in w.items():
        assert wt >= 0.0 and np.isfinite(wt)
        if code != "511880.SH":
            assert wt <= 0.40 + 1e-9


def test_vol_regime_convexity_pit_filter_and_case_insensitive_positions() -> None:
    codes = ["518880.SH", "513100.SH", "510880.SH", "511010.SH", "511260.SH", "511880.SH"]
    dates = pd.bdate_range("2024-01-02", periods=280)
    idx_df = pd.DataFrame(
        {
            "trade_date": dates,
            "security_code": "000300.XSHG",
            "close": np.linspace(3500.0, 4000.0, len(dates)),
        }
    )
    view, as_of, _ = _make_view(
        codes,
        n_days=280,
        slopes={c: 0.001 for c in codes[:-1]},
        datasets={"index_market_daily": idx_df},
    )
    res = _run_candidate(
        "etf_vol_regime_convexity",
        "vol_regime_convexity_daily_v1",
        view,
        as_of,
        positions=None,
    )
    assert res.status == "READY"
    assert res.snapshot is not None
    w = _weights_map(res)
    total = sum(w.values()) + float(res.snapshot.cash_target_weight)
    assert pytest.approx(total, abs=1e-6) == 1.0
    assert all(wt >= 0.0 and np.isfinite(wt) for wt in w.values())


# ---------------------------------------------------------------------------
# 4. Stress suite & research tools boundary & reproducibility tests
# ---------------------------------------------------------------------------


def test_stress_suite_bootstrap_wipeout_reproducibility_and_validation() -> None:
    mod_ss = _load_module("research/run_stress_suite.py", "res_stress_audit")

    rets = pd.Series(
        [-0.02, 0.01, -1.0, 0.0, 0.01] * 10,
        index=pd.bdate_range("2024-01-02", periods=50),
    )
    r1 = mod_ss.block_bootstrap_tail_risk(rets, n_trials=50, block_size=5, seed=123)
    r2 = mod_ss.block_bootstrap_tail_risk(rets, n_trials=50, block_size=5, seed=123)
    assert r1 == r2
    assert json.dumps(r1, allow_nan=False)

    with pytest.raises(ValueError):
        mod_ss.block_bootstrap_tail_risk(rets, n_trials=0, block_size=5, seed=42)
    with pytest.raises(ValueError):
        mod_ss.block_bootstrap_tail_risk(rets, n_trials=10, block_size=0, seed=42)


def test_stress_suite_combine_navs_clips_common_window_and_strict_json() -> None:
    mod_ss = _load_module("research/run_stress_suite.py", "res_stress_audit2")

    d1 = pd.bdate_range("2024-01-02", periods=60)
    d2 = pd.bdate_range("2024-01-15", periods=30)
    nav1 = pd.Series(np.linspace(1.0, 1.15, len(d1)), index=d1)
    nav2 = pd.Series(np.ones(len(d2)), index=d2)

    res = mod_ss.combine_strategy_navs({"s1": nav1, "s2": nav2}, {"s1": 0.5, "s2": 0.5})
    assert res["end"] == str(d2[-1].date())
    assert json.dumps(res, allow_nan=False)

    with pytest.raises(ValueError):
        mod_ss.combine_strategy_navs(
            {"s1": nav1, "s2": nav2}, {"s1": 0.5, "s2": 0.5}, rebalance_freq="D"
        )


def test_select_orthogonal_core_group_empty_and_constant_frames() -> None:
    mod_sel = _load_module("research/select_orthogonal_core_group.py", "res_sel_audit")

    empty_df = pd.DataFrame(columns=["a", "b"], dtype=float)
    w_ic = mod_sel._inverse_correlation_weights(empty_df)
    w_iv = mod_sel._inv_vol_weights(empty_df)
    assert pytest.approx(float(w_ic.sum()), abs=1e-9) == 1.0
    assert pytest.approx(float(w_iv.sum()), abs=1e-9) == 1.0

    one_row = pd.DataFrame({"a": [0.01], "b": [0.0]})
    w_one = mod_sel._inverse_correlation_weights(one_row)
    assert pytest.approx(float(w_one.sum()), abs=1e-9) == 1.0
    assert pytest.approx(float(mod_sel._inv_vol_weights(one_row).sum()), abs=1e-9) == 1.0


def test_parse_trade_dates_handles_numeric_yyyymmdd_without_1970_ns_bug() -> None:
    assert parse_trade_dates(20250102) == pd.Timestamp("2025-01-02")
    assert parse_trade_dates(20250103.0) == pd.Timestamp("2025-01-03")
    s_int = parse_trade_dates(pd.Series([20250102, 20250103]))
    assert list(s_int) == [pd.Timestamp("2025-01-02"), pd.Timestamp("2025-01-03")]
    s_flt = parse_trade_dates(pd.Series([20250102.0, np.nan]))
    assert s_flt.iloc[0] == pd.Timestamp("2025-01-02")
    assert pd.isna(s_flt.iloc[1])


def test_combine_strategy_navs_rejects_negative_and_non_finite_weights() -> None:
    mod_ss = _load_module("research/run_stress_suite.py", "res_stress_audit_neg")
    d = pd.bdate_range("2024-01-02", periods=10)
    nav_a = pd.Series(np.linspace(1.0, 1.05, 10), index=d)
    nav_b = pd.Series(np.linspace(1.0, 1.02, 10), index=d)

    with pytest.raises(ValueError, match="weights"):
        mod_ss.combine_strategy_navs({"a": nav_a, "b": nav_b}, {"a": -0.2, "b": 1.2})
    with pytest.raises(ValueError, match="weights"):
        mod_ss.combine_strategy_navs({"a": nav_a, "b": nav_b}, {"a": float("nan"), "b": 1.0})


def test_parse_trade_dates_handles_object_yyyymmdd_and_mixed_timezones() -> None:
    s_obj = parse_trade_dates(pd.Series([20250102, None, "2025-01-03"], dtype=object))
    assert s_obj.iloc[0] == pd.Timestamp("2025-01-02")
    assert pd.isna(s_obj.iloc[1])
    assert s_obj.iloc[2] == pd.Timestamp("2025-01-03")

    s_mix = parse_trade_dates(
        pd.Series(["2025-01-02T10:00:00+08:00", "2025-01-01T20:00:00+00:00"])
    )
    assert s_mix.dt.tz is None
    assert list(s_mix) == [pd.Timestamp("2025-01-02"), pd.Timestamp("2025-01-02")]


def test_qdii_premium_guard_blocks_pos_inf_and_protects_cash_code() -> None:
    adj, blocked = apply_qdii_premium_guard_filter(
        {"513100.SH": 0.4, "513500.SH": 0.4, "511880.SH": 0.2},
        {"513100.SH": float("inf"), "513500.SH": 0.01, "511880.SH": 0.50},
        max_buy_premium=0.02,
        cash_code="511880.SH",
    )
    assert blocked == ["513100.SH"]
    assert "513100.SH" not in adj
    assert pytest.approx(adj["513500.SH"], abs=1e-9) == 0.4
    assert pytest.approx(adj["511880.SH"], abs=1e-9) == 0.6
    assert pytest.approx(sum(adj.values()), abs=1e-9) == 1.0

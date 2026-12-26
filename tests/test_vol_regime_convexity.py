"""Unit and contract tests for candidate bundle etf_vol_regime_convexity."""

from __future__ import annotations

import importlib.util
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from etf_strategy_admission.cards import load_card
from etf_strategy_admission.models import DecisionContext, PortfolioStateView, PositionSnapshot
from etf_strategy_admission.profiles import load_profile
from etf_strategy_admission.runtime_spec import build_runtime_spec
from etf_strategy_admission.strategy_api import StrategyDataView, StrategyRequest

REPO_ROOT = Path(__file__).resolve().parents[1]
STRAT_DIR = REPO_ROOT / "strategies_candidates" / "etf_vol_regime_convexity"


def _load_candidate_module():
    mod_path = STRAT_DIR / "etf_vol_regime_convexity.py"
    spec = importlib.util.spec_from_file_location("cand_etf_vol_regime_convexity", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


vrc = _load_candidate_module()


def _make_universe() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "security_code": "518880.SH",
                "sleeve": "commodity",
                "tracking_index_id": "AU9999",
                "clone_group_id": "gold",
            },
            {
                "security_code": "513100.SH",
                "sleeve": "global_equity",
                "tracking_index_id": "NDX",
                "clone_group_id": "ndx",
            },
            {
                "security_code": "510880.SH",
                "sleeve": "broad_style",
                "tracking_index_id": "000015",
                "clone_group_id": "div",
            },
            {
                "security_code": "511010.SH",
                "sleeve": "defensive",
                "tracking_index_id": "CGB5Y",
                "clone_group_id": "cgb5",
            },
            {
                "security_code": "511260.SH",
                "sleeve": "defensive",
                "tracking_index_id": "CGB10Y",
                "clone_group_id": "cgb10",
            },
            {
                "security_code": "511880.SH",
                "sleeve": "defensive",
                "tracking_index_id": "MMF",
                "clone_group_id": "mmf",
            },
        ]
    )


def _make_synthetic_datasets(
    n_days: int = 160,
    csi_shock_last: bool = False,
    gold_crash_last: bool = False,
    include_10y: bool = True,
    bond5_below_ma: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    csi = 3500.0 * np.exp(np.linspace(0.0, 0.08, n_days))
    if csi_shock_last:
        csi[-3:] = csi[-4] * np.array([0.99, 0.975, 0.96])

    idx_df = pd.DataFrame({"trade_date": dates, "security_code": "000300.XSHG", "close": csi})

    rows = []
    for code, drift in [("518880.SH", 0.14), ("513100.SH", 0.16), ("510880.SH", 0.10)]:
        px = 5.0 * np.exp(np.linspace(0.0, drift, n_days))
        if code == "518880.SH" and gold_crash_last:
            px[-1] = px[-2] * 0.92
        for dt, p in zip(dates, px):
            rows.append(
                {
                    "trade_date": dt,
                    "security_code": code,
                    "close": float(p),
                    "adj_factor": 1.0,
                    "amount": 1e8,
                }
            )

    b5 = 100.0 * np.exp(np.linspace(0.0, -0.04 if bond5_below_ma else 0.03, n_days))
    for dt, p in zip(dates, b5):
        rows.append(
            {
                "trade_date": dt,
                "security_code": "511010.SH",
                "close": float(p),
                "adj_factor": 1.0,
                "amount": 1e8,
            }
        )
    if include_10y:
        b10 = 105.0 * np.exp(np.linspace(0.0, 0.04, n_days))
        for dt, p in zip(dates, b10):
            rows.append(
                {
                    "trade_date": dt,
                    "security_code": "511260.SH",
                    "close": float(p),
                    "adj_factor": 1.0,
                    "amount": 1e8,
                }
            )
    mmf = 100.0 * np.exp(np.linspace(0.0, 0.015, n_days))
    for dt, p in zip(dates, mmf):
        rows.append(
            {
                "trade_date": dt,
                "security_code": "511880.SH",
                "close": float(p),
                "adj_factor": 1.0,
                "amount": 1e8,
            }
        )

    return idx_df, pd.DataFrame(rows), dates


def _make_request(
    idx_df: pd.DataFrame,
    mkt_df: pd.DataFrame,
    dates: pd.DatetimeIndex,
    portfolio_state: PortfolioStateView | None = None,
) -> StrategyRequest:
    card = load_card(STRAT_DIR / "strategy.yaml")
    prof = load_profile(
        STRAT_DIR / "profiles" / "vol_regime_convexity_daily_v1.yaml",
        strategy_id="etf_vol_regime_convexity",
        strategy_version="v1",
        profile_id="vol_regime_convexity_daily_v1",
    )
    rt = build_runtime_spec(
        card,
        allocation=0.20,
        profile_id="vol_regime_convexity_daily_v1",
        mode="research",
        profile=prof,
    )
    as_of = dates[-1].date()
    dt_close = datetime(as_of.year, as_of.month, as_of.day, 15, 0)
    ctx = DecisionContext(
        run_id="unit_test_vrc",
        as_of_date=as_of,
        known_cutoff=dt_close,
        decision_at=dt_close,
        effective_from=dt_close + timedelta(days=1),
        mode="research",
        data_snapshot_id="unit_snap",
    )
    view = StrategyDataView(
        mkt_df,
        _make_universe(),
        dates[-1],
        pd.Timestamp(dt_close),
        _dataset_frames={"index_market_daily": idx_df},
    )
    return StrategyRequest(rt, ctx, view, portfolio_state=portfolio_state)


def test_candidate_card_and_profiles_load_cleanly() -> None:
    card = load_card(STRAT_DIR / "strategy.yaml")
    assert card.strategy_id == "etf_vol_regime_convexity"
    assert card.family == "timing_overlay"
    for pid in ("vol_regime_convexity_daily_v1", "fixture_v1"):
        prof = load_profile(
            STRAT_DIR / "profiles" / f"{pid}.yaml",
            strategy_id="etf_vol_regime_convexity",
            strategy_version="v1",
            profile_id=pid,
        )
        assert prof.profile_id == pid


def test_calm_regime_allocates_capped_risky_sleeves_and_pit_10y_bond() -> None:
    idx_df, mkt_df, dates = _make_synthetic_datasets(csi_shock_last=False, include_10y=True)
    res = vrc.generate_intent(_make_request(idx_df, mkt_df, dates))
    assert not res.intents.empty
    w = dict(zip(res.intents["security_code"], res.intents["target_weight"]))
    assert pytest.approx(sum(w.values()), abs=1e-6) == 1.0
    assert w.get("518880.SH", 0.0) <= 0.35 + 1e-6
    assert w.get("510880.SH", 0.0) <= 0.18 + 1e-6
    assert w.get("513100.SH", 0.0) <= 0.30 + 1e-6
    assert sum(w.get(c, 0.0) for c in ("518880.SH", "510880.SH", "513100.SH")) <= 0.70 + 1e-6
    assert w.get("511260.SH", 0.0) >= 0.29


def test_crisis_shock_flights_100pct_to_defensive_treasury() -> None:
    idx_df, mkt_df, dates = _make_synthetic_datasets(csi_shock_last=True, include_10y=True)
    state = PortfolioStateView(
        as_of_date=dates[-1].date(),
        nav=1_000_000.0,
        cash=0.0,
        peak_nav=1_000_000.0,
        current_drawdown=0.0,
        positions={
            "518880.SH": PositionSnapshot(
                "518880.SH", 50000, 5.0, 300_000.0, 0.30, 5, 5.5, 0.1
            ),
            "513100.SH": PositionSnapshot(
                "513100.SH", 50000, 5.0, 250_000.0, 0.25, 5, 5.5, 0.1
            ),
            "511260.SH": PositionSnapshot(
                "511260.SH", 4000, 105.0, 450_000.0, 0.45, 20, 108.0, 0.02
            ),
        },
    )
    res = vrc.generate_intent(_make_request(idx_df, mkt_df, dates, portfolio_state=state))
    assert not res.intents.empty
    w = dict(zip(res.intents["security_code"], res.intents["target_weight"]))
    assert set(w.keys()) == {"511260.SH"}
    assert pytest.approx(w["511260.SH"], abs=1e-6) == 1.0


def test_hard_trailing_stop_and_max_hold_exit() -> None:
    idx_df, mkt_df, dates = _make_synthetic_datasets(
        csi_shock_last=False, gold_crash_last=True, include_10y=False
    )
    state = PortfolioStateView(
        as_of_date=dates[-1].date(),
        nav=1_000_000.0,
        cash=0.0,
        peak_nav=1_000_000.0,
        current_drawdown=0.0,
        positions={
            "518880.SH": PositionSnapshot(
                "518880.SH", 50000, 5.0, 300_000.0, 0.30, 10, 5.8, -0.08
            ),
            "513100.SH": PositionSnapshot(
                "513100.SH", 50000, 5.0, 250_000.0, 0.25, 39, 5.5, 0.05
            ),
            "511010.SH": PositionSnapshot(
                "511010.SH", 4000, 100.0, 450_000.0, 0.45, 20, 102.0, 0.01
            ),
        },
    )
    res = vrc.generate_intent(_make_request(idx_df, mkt_df, dates, portfolio_state=state))
    assert not res.intents.empty
    w = dict(zip(res.intents["security_code"], res.intents["target_weight"]))
    assert "518880.SH" not in w
    assert "513100.SH" not in w
    assert "511010.SH" in w


def test_bond_bear_guard_switches_to_mmf() -> None:
    idx_df, mkt_df, dates = _make_synthetic_datasets(
        csi_shock_last=True, include_10y=False, bond5_below_ma=True
    )
    res = vrc.generate_intent(_make_request(idx_df, mkt_df, dates))
    assert not res.intents.empty
    w = dict(zip(res.intents["security_code"], res.intents["target_weight"]))
    assert set(w.keys()) == {"511880.SH"}
    assert pytest.approx(w["511880.SH"], abs=1e-6) == 1.0

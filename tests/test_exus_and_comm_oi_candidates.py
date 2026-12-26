"""Unit and contract tests for W5 Ex-US Slow Trend + PremGuard and W4 Commodity OI Trend."""

from __future__ import annotations

import importlib.util
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from etf_strategy_admission.cards import load_card
from etf_strategy_admission.data.views import StrategyDataView
from etf_strategy_admission.models import DecisionContext
from etf_strategy_admission.profiles import load_profile
from etf_strategy_admission.runtime_spec import build_runtime_spec
from etf_strategy_admission.strategy_api import StrategyRequest

CANDIDATE_SPECS = (
    ("etf_exus_slow_trend_premguard", "exus_ma200_premguard_v1"),
    ("etf_exus_slow_trend_premguard", "fixture_v1"),
    ("etf_comm_futures_oi_trend", "comm_oi_dual_ma_vt8_v1"),
    ("etf_comm_futures_oi_trend", "fixture_v1"),
)


def _load_entrypoint(bundle_dir: Path, strategy_id: str):
    mod_path = bundle_dir / f"{strategy_id}.py"
    spec = importlib.util.spec_from_file_location(f"cand_new_{strategy_id}", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.generate_intent


def _make_context(as_of: date) -> DecisionContext:
    tz_sh = timezone(timedelta(hours=8))
    dec_at = datetime(as_of.year, as_of.month, as_of.day, 15, 0, tzinfo=tz_sh)
    return DecisionContext(
        run_id="unit_test_new_candidates",
        as_of_date=as_of,
        known_cutoff=dec_at,
        decision_at=dec_at,
        effective_from=dec_at + timedelta(days=1),
        data_snapshot_id="unit_test_snap",
        mode="admission",
    )


def _make_view(
    *,
    n_days: int = 240,
    drift_override: dict[str, float] | None = None,
    datasets: dict[str, pd.DataFrame] | None = None,
) -> tuple[StrategyDataView, date, pd.DatetimeIndex]:
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    rng = np.random.default_rng(2026)
    drift_override = drift_override or {}
    codes = [
        ("513030.SH", "cross_border", "DAX"),
        ("513520.SH", "cross_border", "N225"),
        ("159920.SZ", "cross_border", "HSI"),
        ("159985.SZ", "commodity", "SOYMEAL"),
        ("159980.SZ", "commodity", "NONFERROUS"),
        ("159981.SZ", "commodity", "ENERGY"),
        ("511880.SH", "defensive", "MMF"),
    ]
    inst_rows = []
    px_rows = []
    for code, sleeve, tid in codes:
        inst_rows.append(
            {
                "security_code": code,
                "listing_date": "2015-01-01",
                "asset_type": "etf",
                "sleeve": sleeve,
                "tracking_index_id": tid,
                "clone_group_id": tid,
                "delisting_date": None,
                "cross_border": sleeve == "cross_border",
                "currency": "CNY",
                "exchange": "SSE" if code.endswith(".SH") else "SZSE",
            }
        )
        drift = drift_override.get(code, 0.0012 if sleeve != "defensive" else 0.0001)
        vol = 0.008 if sleeve != "defensive" else 0.0005
        rets = rng.normal(drift, vol, size=n_days)
        closes = 1.0 * np.cumprod(1.0 + rets)
        for dt, c in zip(dates, closes):
            px_rows.append(
                {
                    "trade_date": dt,
                    "security_code": code,
                    "open": float(c),
                    "close": float(c),
                    "amount": 50_000_000.0,
                }
            )

    as_of_ts = pd.Timestamp(dates[-1])
    view = StrategyDataView(
        _price_frame=pd.DataFrame(px_rows),
        _instrument_frame=pd.DataFrame(inst_rows),
        as_of=as_of_ts,
        known_cutoff=as_of_ts + pd.Timedelta(hours=18),
        _dataset_frames=datasets or {},
    )
    return view, as_of_ts.date(), dates


@pytest.mark.parametrize("strategy_id,profile_id", CANDIDATE_SPECS)
def test_new_pass_candidates_contract_and_zero_leverage(
    strategy_id: str,
    profile_id: str,
) -> None:
    root = Path(__file__).parents[1]
    bundle_dir = root / "strategies_candidates" / strategy_id
    card = load_card(bundle_dir / "strategy.yaml")
    prof_path = bundle_dir / "profiles" / f"{profile_id}.yaml"
    assert prof_path.is_file()

    profile = load_profile(
        prof_path,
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
    view, as_of, _ = _make_view(n_days=240)
    generate_intent = _load_entrypoint(bundle_dir, strategy_id)
    res = generate_intent(StrategyRequest(runtime=runtime, context=_make_context(as_of), data=view))

    assert res.status == "READY"
    assert res.snapshot is not None
    w_sum = float(res.intents["target_weight"].sum()) + float(res.snapshot.cash_target_weight)
    assert abs(w_sum - 1.0) < 1e-6
    assert (res.intents["target_weight"] >= 0.0).all()
    assert (res.intents["target_weight"] <= 1.0 + 1e-9).all()


def test_exus_pit_premium_guard_blocks_high_premium_and_ignores_future_leak() -> None:
    root = Path(__file__).parents[1]
    bundle_dir = root / "strategies_candidates" / "etf_exus_slow_trend_premguard"
    card = load_card(bundle_dir / "strategy.yaml")
    profile = load_profile(
        bundle_dir / "profiles" / "exus_ma200_premguard_v1.yaml",
        strategy_id="etf_exus_slow_trend_premguard",
        strategy_version="v1",
        profile_id="exus_ma200_premguard_v1",
    )
    runtime = build_runtime_spec(
        card,
        allocation=1.0,
        profile=profile,
        profile_id="exus_ma200_premguard_v1",
        mode="admission",
    )

    _, _, dates = _make_view(n_days=240)
    # 513030.SH has >2.5% premium at T-2 (should be blocked);
    # 513520.SH has 0.5% at T-2 and 9.0% at T (same-day leak must be ignored!).
    nav_rows = [
        {"trade_date": dates[-3], "security_code": "513030.SH", "premium_rate": 0.045},
        {"trade_date": dates[-3], "security_code": "513520.SH", "premium_rate": 0.005},
        {"trade_date": dates[-1], "security_code": "513520.SH", "premium_rate": 0.090},
        {"trade_date": dates[-3], "security_code": "159920.SZ", "premium_rate": 0.002},
    ]
    view, as_of, _ = _make_view(
        n_days=240,
        drift_override={"513030.SH": 0.0025, "513520.SH": 0.0025, "159920.SZ": 0.0025},
        datasets={"etf_qdii_nav": pd.DataFrame(nav_rows)},
    )
    generate_intent = _load_entrypoint(bundle_dir, "etf_exus_slow_trend_premguard")
    res = generate_intent(StrategyRequest(runtime=runtime, context=_make_context(as_of), data=view))

    assert res.status == "READY"
    weights = dict(zip(res.intents["security_code"], res.intents["target_weight"]))
    assert "513030.SH" not in weights
    assert weights.get("513520.SH", 0.0) > 0.0
    assert weights.get("159920.SZ", 0.0) > 0.0
    assert weights.get("511880.SH", 0.0) > 0.0
    assert abs(sum(weights.values()) - 1.0) < 1e-6


def test_comm_oi_confirmation_scales_half_when_oi_contracting_and_blocks_t0_leak() -> None:
    root = Path(__file__).parents[1]
    bundle_dir = root / "strategies_candidates" / "etf_comm_futures_oi_trend"
    card = load_card(bundle_dir / "strategy.yaml")
    profile = load_profile(
        bundle_dir / "profiles" / "comm_oi_dual_ma_vt8_v1.yaml",
        strategy_id="etf_comm_futures_oi_trend",
        strategy_version="v1",
        profile_id="comm_oi_dual_ma_vt8_v1",
    )
    runtime = build_runtime_spec(
        card,
        allocation=1.0,
        profile=profile,
        profile_id="comm_oi_dual_ma_vt8_v1",
        mode="admission",
    )

    _, _, dates = _make_view(n_days=150)
    # Build two views with identical prices: one where M0 OI expands, one where M0 OI contracts.
    oi_expand_rows = []
    oi_contract_rows = []
    for i, dt in enumerate(dates[:-1]):  # strictly up to T-1
        oi_expand_rows.append(
            {"trade_date": dt, "symbol": "M0", "open_interest": 1000.0 + i * 20.0}
        )
        oi_contract_rows.append(
            {"trade_date": dt, "symbol": "M0", "open_interest": 5000.0 - i * 20.0}
        )
    # Inject a huge T-0 spike into contracting dataset; strict T-1 filter must ignore it.
    oi_contract_rows.append({"trade_date": dates[-1], "symbol": "M0", "open_interest": 1_000_000.0})

    drifts = {"159985.SZ": 0.0025, "159980.SZ": -0.0025, "159981.SZ": -0.0025}
    view_exp, as_of, _ = _make_view(
        n_days=150,
        drift_override=drifts,
        datasets={"futures_open_interest": pd.DataFrame(oi_expand_rows)},
    )
    view_con, _, _ = _make_view(
        n_days=150,
        drift_override=drifts,
        datasets={"futures_open_interest": pd.DataFrame(oi_contract_rows)},
    )

    generate_intent = _load_entrypoint(bundle_dir, "etf_comm_futures_oi_trend")
    res_exp = generate_intent(
        StrategyRequest(runtime=runtime, context=_make_context(as_of), data=view_exp)
    )
    res_con = generate_intent(
        StrategyRequest(runtime=runtime, context=_make_context(as_of), data=view_con)
    )

    w_exp = dict(zip(res_exp.intents["security_code"], res_exp.intents["target_weight"]))
    w_con = dict(zip(res_con.intents["security_code"], res_con.intents["target_weight"]))
    assert w_exp["159985.SZ"] > 0.0
    assert w_con["159985.SZ"] == pytest.approx(0.5 * w_exp["159985.SZ"], rel=1e-6)
    assert "159980.SZ" not in w_exp
    assert "159981.SZ" not in w_exp
    assert abs(sum(w_con.values()) - 1.0) < 1e-6


def test_insufficient_history_returns_no_rebalance_and_candidate_pools_registered() -> None:
    root = Path(__file__).parents[1]
    pools = yaml.safe_load(
        (root / "strategies_candidates" / "universe_memberships_candidates.yaml").read_text(
            encoding="utf-8"
        )
    )["universes"]
    assert "exus_qdii_slow_trend_pool" in pools
    assert "comm_futures_oi_trend_pool" in pools

    view, as_of, _ = _make_view(n_days=20)
    for strategy_id, profile_id in (
        ("etf_exus_slow_trend_premguard", "exus_ma200_premguard_v1"),
        ("etf_comm_futures_oi_trend", "comm_oi_dual_ma_vt8_v1"),
    ):
        bundle_dir = root / "strategies_candidates" / strategy_id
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
        generate_intent = _load_entrypoint(bundle_dir, strategy_id)
        res = generate_intent(
            StrategyRequest(runtime=runtime, context=_make_context(as_of), data=view)
        )
        assert res.status == "NO_REBALANCE"

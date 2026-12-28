"""Minimal reproduction unit tests for ESL red-team audit regressions."""

from __future__ import annotations

import ast
import importlib.util
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from etf_strategy_admission.data.views import StrategyDataView
from etf_strategy_admission.models import DecisionContext
from etf_strategy_admission.strategy_api import StrategyRequest

from etf_strategy_lab.strategies.etf_option_vrp_skew_hrp.etf_option_vrp_skew_hrp import (
    generate_intent as gen_option_hrp,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_ctx(as_of_ts: pd.Timestamp, run_id: str) -> DecisionContext:
    d = date.fromisoformat(as_of_ts.strftime("%Y-%m-%d"))
    ts = datetime(d.year, d.month, d.day, 15, 0, tzinfo=timezone.utc)
    return DecisionContext(
        run_id=run_id,
        as_of_date=d,
        known_cutoff=ts,
        decision_at=ts,
        effective_from=ts,
        mode="backtest",
        data_snapshot_id="test_snap",
    )


def _load_candidate_module(rel_path: str):
    mod_path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_path.stem, mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_vol_regime_convexity_no_double_hfq_adjustment() -> None:
    """2-for-1 split (raw_close halves, adj_factor doubles) must keep HFQ series flat."""
    mod = _load_candidate_module(
        "strategies_candidates/etf_vol_regime_convexity/etf_vol_regime_convexity.py"
    )
    dates = pd.bdate_range("2024-01-02", periods=140)
    raw_close = np.where(np.arange(len(dates)) < 100, 2.0, 1.0)
    adj_factor = np.where(np.arange(len(dates)) < 100, 1.0, 2.0)
    prices = pd.DataFrame(
        {
            "trade_date": dates,
            "security_code": "510880.SH",
            "open": raw_close,
            "high": raw_close,
            "low": raw_close,
            "close": raw_close,
            "adj_factor": adj_factor,
        }
    )
    inst = pd.DataFrame(
        [
            {
                "security_code": "510880.SH",
                "asset_type": "etf",
                "sleeve": "dividend",
                "tracking_index_id": "000015.SH",
                "clone_group_id": "div",
            }
        ]
    )
    view = StrategyDataView(
        _price_frame=prices,
        _instrument_frame=inst,
        as_of=dates[-1],
        known_cutoff=dates[-1],
        price_mode="hfq",
    )
    hfq_df = view.prices(price_mode="hfq")
    series = mod._adj_close_series(hfq_df, "510880.SH")
    assert len(series) == len(dates)
    assert np.allclose(series.to_numpy(dtype=float), 2.0, atol=1e-9)


def test_exus_premguard_uses_raw_close_not_hfq_against_unit_nav() -> None:
    """QDII premium guard must compare raw close (not HFQ close) against unit_nav."""
    mod = _load_candidate_module(
        "strategies_candidates/etf_exus_slow_trend_premguard/etf_exus_slow_trend_premguard.py"
    )
    dates = pd.bdate_range("2024-01-02", periods=220)
    raw_px = np.linspace(1.0, 1.5, len(dates))
    price_rows = []
    for dt, px in zip(dates, raw_px, strict=True):
        price_rows.append(
            {
                "trade_date": dt,
                "security_code": "513520.SH",
                "open": px,
                "high": px,
                "low": px,
                "close": px,
                "adj_factor": 1.8,
            }
        )
        price_rows.append(
            {
                "trade_date": dt,
                "security_code": "511880.SH",
                "open": 100.0,
                "high": 100.0,
                "low": 100.0,
                "close": 100.0,
                "adj_factor": 1.0,
            }
        )
    prices = pd.DataFrame(price_rows)
    nav_df = pd.DataFrame(
        {
            "trade_date": dates[:-2],
            "security_code": "513520.SH",
            "unit_nav": raw_px[:-2],
        }
    )
    inst = pd.DataFrame(
        [
            {
                "security_code": "513520.SH",
                "asset_type": "etf",
                "sleeve": "global_equity",
                "tracking_index_id": "N225",
                "clone_group_id": "jp",
            },
            {
                "security_code": "511880.SH",
                "asset_type": "etf",
                "sleeve": "cash",
                "tracking_index_id": "MMF",
                "clone_group_id": "cash",
            },
        ]
    )
    view = StrategyDataView(
        _price_frame=prices,
        _instrument_frame=inst,
        as_of=dates[-1],
        known_cutoff=dates[-1],
        _dataset_frames={"etf_qdii_nav": nav_df},
        price_mode="hfq",
    )
    req = StrategyRequest(
        context=_make_ctx(dates[-1], "test_exus_raw_nav"),
        data=view,
        runtime=SimpleNamespace(
            max_single_etf_weight=None,
            max_sleeve_weight=None,
            selection_config={},
            risk_budget={},
            profile_id="test_profile",
            universe_id="test_universe",
            runtime_spec_hash="test_hash",
            strategy_id="etf_exus_slow_trend_premguard",
            strategy_version="1.0",
            signal_config={
                "exus_codes": ["513520.SH"],
                "ma_window": 200,
                "vol_window": 60,
                "use_prem_guard": True,
                "max_buy_premium": 0.025,
                "nav_lag_sessions": 2,
                "cash_code": "511880.SH",
            },
        ),
    )
    res = mod.generate_intent(req)
    assert res.status == "READY"
    weights = dict(zip(res.intents["security_code"], res.intents["target_weight"], strict=True))
    assert weights.get("513520.SH", 0.0) > 0.20


def test_option_vrp_skew_hrp_handles_unilateral_holiday_nans_without_future_warning() -> None:
    """NaN gaps from unilateral holidays must not emit FutureWarning in pct_change."""
    dates = pd.bdate_range("2024-01-02", periods=150)
    rng = np.random.default_rng(42)
    codes = ["510300.SH", "513100.SH", "518880.SH", "510880.SH", "511010.SH"]
    rows = []
    for code in codes:
        px = 1.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.01, len(dates)))
        for idx, (dt, val) in enumerate(zip(dates, px, strict=True)):
            if code == "513100.SH" and idx in (50, 90, 120):
                continue
            rows.append(
                {
                    "trade_date": dt,
                    "security_code": code,
                    "open": val,
                    "high": val,
                    "low": val,
                    "close": val,
                }
            )
    prices = pd.DataFrame(rows)
    inst = pd.DataFrame(
        [
            {
                "security_code": c,
                "asset_type": "etf",
                "sleeve": "bond" if c == "511010.SH" else "risky",
                "tracking_index_id": c,
                "clone_group_id": c,
            }
            for c in codes
        ]
    )
    opt_df = pd.DataFrame(
        {
            "trade_date": dates,
            "underlying_code": "510300.SH",
            "atm_iv": np.full(len(dates), 0.18),
            "skew_25d": np.full(len(dates), 0.02),
            "pcr_oi": np.full(len(dates), 0.9),
        }
    )
    view = StrategyDataView(
        _price_frame=prices,
        _instrument_frame=inst,
        as_of=dates[-1],
        known_cutoff=dates[-1],
        _dataset_frames={"etf_option_iv_surface": opt_df},
        price_mode="hfq",
    )
    req = StrategyRequest(
        context=_make_ctx(dates[-1], "test_opt_hrp_nan"),
        data=view,
        runtime=SimpleNamespace(
            max_single_etf_weight=None,
            max_sleeve_weight=None,
            selection_config={},
            risk_budget={},
            profile_id="test_profile",
            universe_id="test_universe",
            runtime_spec_hash="test_hash",
            strategy_id="etf_option_vrp_skew_hrp",
            strategy_version="1.0",
            signal_config={},
        ),
    )
    res = gen_option_hrp(req)
    assert res.status == "READY"
    assert not res.intents.empty


def test_esl_ast_guards_pct_change_strict_json_and_no_silent_except_pass() -> None:
    """Enforce fill_method=None on pct_change, allow_nan=False on JSON, and no silent pass."""
    pct_violations: list[str] = []
    json_violations: list[str] = []
    except_violations: list[str] = []

    for root in (
        REPO_ROOT / "src",
        REPO_ROOT / "strategies_candidates",
        REPO_ROOT / "research",
        REPO_ROOT / "data_legacy",
    ):
        if not root.exists():
            continue
        for py_path in sorted(root.rglob("*.py")):
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            rel = py_path.relative_to(REPO_ROOT)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if node.func.attr == "pct_change" and root.name in (
                        "src",
                        "strategies_candidates",
                    ):
                        kw_names = {kw.arg for kw in node.keywords}
                        if "fill_method" not in kw_names:
                            pct_violations.append(f"{rel}:{node.lineno}")
                    if (
                        node.func.attr in {"dump", "dumps"}
                        and isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "json"
                    ):
                        allow_nan_kw = [kw for kw in node.keywords if kw.arg == "allow_nan"]
                        if (
                            not allow_nan_kw
                            or not isinstance(allow_nan_kw[0].value, ast.Constant)
                            or allow_nan_kw[0].value.value is not False
                        ):
                            json_violations.append(f"{rel}:{node.lineno}")
                if isinstance(node, ast.ExceptHandler):
                    if (
                        len(node.body) == 1
                        and isinstance(node.body[0], ast.Pass)
                        and (
                            node.type is None
                            or (isinstance(node.type, ast.Name) and node.type.id == "Exception")
                        )
                    ):
                        except_violations.append(f"{rel}:{node.lineno}")

    assert not pct_violations, f"pct_change() missing fill_method=None: {pct_violations}"
    assert not json_violations, f"json.dump/dumps missing allow_nan=False: {json_violations}"
    assert not except_violations, f"Silent except Exception: pass found: {except_violations}"


# ==============================================================================
# Round 2 Red-Team Regression Tests (R2-05 ~ R2-07)
# ==============================================================================


def test_r2_05_global_offensive_trend_blocks_same_day_qdii_nav_lookahead() -> None:
    """R2-05: _latest_qdii_premium blocks same-day official nav look-ahead."""
    from etf_strategy_lab.strategies.etf_global_offensive_trend.etf_global_offensive_trend import (
        _latest_qdii_premium,
    )

    as_of = pd.Timestamp("2025-03-10")
    # Case 1: Only same-day official nav (iopv NaN) -> fall back to T-1 nav
    nav_df = pd.DataFrame(
        [
            {
                "trade_date": "2025-03-07",
                "security_code": "513100.SH",
                "nav": 1.00,
                "iopv": float("nan"),
            },
            {
                "trade_date": "2025-03-10",
                "security_code": "513100.SH",
                "nav": 1.50,
                "iopv": float("nan"),
            },
        ]
    )
    prem = _latest_qdii_premium(nav_df, "513100.SH", close_val=1.10, as_of=as_of)
    assert prem is not None
    # Must use 2025-03-07 nav=1.00 => 1.10/1.00 - 1 = +0.10, NOT 2025-03-10 nav=1.50
    assert abs(prem - 0.10) < 1e-9

    # Case 2: Same-day valid iopv IS known at T close -> allowed
    nav_df_iopv = pd.DataFrame(
        [
            {"trade_date": "2025-03-07", "security_code": "513100.SH", "nav": 1.00, "iopv": 1.00},
            {"trade_date": "2025-03-10", "security_code": "513100.SH", "nav": 1.50, "iopv": 1.05},
        ]
    )
    prem_iopv = _latest_qdii_premium(nav_df_iopv, "513100.SH", close_val=1.10, as_of=as_of)
    assert prem_iopv is not None
    assert abs(prem_iopv - (1.10 / 1.05 - 1.0)) < 1e-9

    # Case 3: Trailing NaN row on as_of must not blind the guard; unit_nav column supported
    nav_df_nan_tail = pd.DataFrame(
        [
            {"trade_date": "2025-03-07", "security_code": "513100.SH", "unit_nav": 1.00},
            {"trade_date": "2025-03-10", "security_code": "513100.SH", "unit_nav": float("nan")},
        ]
    )
    prem_unit = _latest_qdii_premium(nav_df_nan_tail, "513100.SH", close_val=1.08, as_of=as_of)
    assert prem_unit is not None
    assert abs(prem_unit - 0.08) < 1e-9

    # Case 4: Single-row same-day official nav with NaN iopv must fail closed (return None)
    nav_df_same_day_only = pd.DataFrame(
        [
            {
                "trade_date": "2025-03-10",
                "security_code": "513100.SH",
                "nav": 1.50,
                "iopv": float("nan"),
            }
        ]
    )
    assert (
        _latest_qdii_premium(nav_df_same_day_only, "513100.SH", close_val=1.10, as_of=as_of)
        is None
    )


def test_r2_06_candidate_strategies_handle_zero_price_bar_without_runtime_warning() -> None:
    """R2-06: Candidate strategies sanitize close<=0 without RuntimeWarning."""
    import importlib
    import warnings
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from etf_strategy_admission.data.views import StrategyDataView
    from etf_strategy_admission.models import DecisionContext
    from etf_strategy_admission.runtime_spec import RuntimeSpec
    from etf_strategy_admission.strategy_api import StrategyRequest

    dates = pd.bdate_range("2024-01-02", periods=260)
    codes = [
        "518880.SH",
        "159985.SZ",
        "159980.SZ",
        "513520.SH",
        "513030.SH",
        "510300.SH",
        "510880.SH",
        "511010.SH",
        "511880.SH",
    ]
    rng = np.random.default_rng(7)
    rows = []
    for idx, code in enumerate(codes):
        px = 1.0 + 0.1 * idx
        for di, dt in enumerate(dates):
            px = max(0.3, px * (1.0 + rng.normal(0.001, 0.01)))
            c = 0.0 if (idx == 1 and di == len(dates) - 5) else px
            rows.append(
                {
                    "trade_date": pd.Timestamp(dt),
                    "security_code": code,
                    "open": c,
                    "high": c,
                    "low": c,
                    "close": c,
                    "volume": 1e6,
                    "amount": 1e7,
                    "adj_factor": 1.0,
                }
            )
    prices = pd.DataFrame(rows)
    instruments = pd.DataFrame(
        [
            {
                "security_code": c,
                "name": f"ETF_{i}",
                "sleeve": "commodity" if i < 3 else "equity",
                "asset_class": "commodity" if i < 3 else "equity",
                "tracking_index_id": f"IDX_{i}",
                "clone_group_id": f"GRP_{i}",
                "cross_border": False,
                "cash_equivalent": c == "511880.SH",
                "listing_date": pd.Timestamp("2015-01-01"),
                "delisting_date": pd.NaT,
            }
            for i, c in enumerate(codes)
        ]
    )
    as_of = pd.Timestamp(dates[-1])
    tz = ZoneInfo("Asia/Shanghai")
    ctx = DecisionContext(
        run_id="r2_06",
        as_of_date=as_of.date(),
        known_cutoff=datetime(as_of.year, as_of.month, as_of.day, 16, 0, tzinfo=tz),
        decision_at=datetime(as_of.year, as_of.month, as_of.day, 16, 0, tzinfo=tz),
        effective_from=(as_of + pd.Timedelta(days=1)).date(),
        mode="research",
        data_snapshot_id="r2_06_snap",
        calendar_id="SSE",
    )
    view = StrategyDataView(prices, instruments, as_of, pd.Timestamp(ctx.known_cutoff))
    candidates = [
        "etf_comm_futures_oi_trend",
        "etf_exus_slow_trend_premguard",
        "etf_pure_commodity_futures_vt",
        "etf_sector_ir_ensemble_vt",
        "etf_tsmom_ewma_multi_horizon",
        "etf_vol_regime_convexity",
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for sid in candidates:
            mod = importlib.import_module(f"strategies_candidates.{sid}.{sid}")
            rt = RuntimeSpec(
                strategy_id=sid,
                strategy_version="v1",
                card_sha256="0" * 64,
                family="trend",
                role="Diversifier",
                allocation=1.0,
                profile_id="default",
                primary_execution_model="next_open",
                allowed_execution_models=("next_open",),
                max_portfolio_weight=1.0,
                max_single_etf_weight=1.0,
                max_sleeve_weight=1.0,
                max_underlying_weight=1.0,
                risk_budget_hash="0" * 64,
                mode="research",
                signal_config={},
                universe_config={"codes": codes},
            )
            try:
                res = mod.generate_intent(
                    StrategyRequest(runtime=rt, context=ctx, data=view, trigger="schedule")
                )
            except ValueError as exc:
                assert "etf_market_daily contains invalid" in str(exc)
                continue
            if res.intents is not None and not res.intents.empty:
                w = pd.to_numeric(res.intents["target_weight"], errors="coerce")
                assert w.notna().all() and np.isfinite(w).all() and (w >= 0.0).all()


def test_r3_05_r3_06_bab_and_overnight_sanitize_inf_prices_without_warning() -> None:
    """R3-05 & R3-06: +inf close/open must not trigger RuntimeWarning in BAB or overnight mom."""
    import warnings

    from etf_strategy_lab.strategies.etf_absorption_hrp.etf_absorption_hrp import (
        generate_intent as gen_ar_hrp,
    )
    from etf_strategy_lab.strategies.etf_ashare_bab_erp_quality.etf_ashare_bab_erp_quality import (
        generate_intent as gen_bab,
    )
    from etf_strategy_lab.strategies.etf_epo_lowcorr.etf_epo_lowcorr import (
        generate_intent as gen_epo,
    )
    from etf_strategy_lab.strategies.etf_overnight_momentum.etf_overnight_momentum import (
        generate_intent as gen_on,
    )

    dates = pd.bdate_range("2023-01-03", periods=280)
    codes = ["510300.SH", "510500.SH", "510880.SH", "511010.SH", "511880.SH", "159915.SZ"]
    rng = np.random.default_rng(11)
    rows = []
    for code in codes:
        c = 2.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, len(dates))))
        o = c * 0.999
        c[-8] = np.inf
        c[-3] = np.nan
        for i in range(len(dates)):
            rows.append(
                {
                    "trade_date": dates[i],
                    "security_code": code,
                    "open": o[i],
                    "high": c[i],
                    "low": c[i],
                    "close": c[i],
                    "volume": 1e6,
                    "amount": 2e6,
                    "adj_factor": 1.0,
                }
            )
    prices = pd.DataFrame(rows)
    inst = pd.DataFrame(
        {
            "security_code": codes,
            "listing_date": pd.Timestamp("2020-01-01"),
            "asset_class": ["bond" if c.startswith("511") else "equity" for c in codes],
            "sleeve": ["defensive" if c.startswith("511") else "equity" for c in codes],
            "tracking_index_id": [f"I{i}" for i in range(len(codes))],
            "clone_group_id": [f"G{i}" for i in range(len(codes))],
            "settlement_cycle": ["T+1"] * len(codes),
        }
    )
    as_of_ts = pd.Timestamp(dates[-1])
    ctx = _make_ctx(as_of_ts, "r3_inf_test")
    view = StrategyDataView(
        _price_frame=prices,
        _instrument_frame=inst,
        as_of=as_of_ts,
        known_cutoff=as_of_ts + pd.Timedelta(hours=15),
    )
    for fn, sid in (
        (gen_bab, "etf_ashare_bab_erp_quality"),
        (gen_on, "etf_overnight_momentum"),
        (gen_ar_hrp, "etf_absorption_hrp"),
        (gen_epo, "etf_epo_lowcorr"),
    ):
        runtime = SimpleNamespace(
            strategy_id=sid,
            strategy_version="1.0.0",
            profile_id="test",
            runtime_spec_hash="h",
            parameters={},
            universe_id="u",
            signal_config={},
            allocation_config={},
            risk_config={},
            rebalance_config={},
            execution_config={},
            universe_config={},
            max_single_etf_weight=1.0,
            max_gross_exposure=1.0,
            min_cash_weight=0.0,
            max_positions=10,
        )
        req = StrategyRequest(runtime=runtime, context=ctx, data=view)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            try:
                res = fn(req)
            except ValueError as exc:
                assert "etf_market_daily contains invalid" in str(exc)
                continue
        assert res is not None


def test_r3_07_usd_and_qdii_handle_tz_aware_dates() -> None:
    """R3-07: tz-aware trade_date in FX/NAV datasets must not crash PIT filtering or merge."""
    from etf_strategy_lab.strategies.etf_qdii_premium_guard.etf_qdii_premium_guard import (
        generate_intent as gen_qdii,
    )
    from etf_strategy_lab.strategies.etf_usd_trend_gated.etf_usd_trend_gated import (
        generate_intent as gen_usd,
    )

    dates_naive = pd.bdate_range("2023-01-03", periods=280)
    dates_tz = dates_naive.tz_localize("Asia/Shanghai")
    codes = ["513100.SH", "513500.SH", "511010.SH", "511880.SH"]
    rng = np.random.default_rng(13)
    p_rows, n_rows = [], []
    for code in codes:
        c = 2.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, len(dates_naive))))
        for i in range(len(dates_naive)):
            p_rows.append(
                {
                    "trade_date": dates_naive[i],
                    "security_code": code,
                    "open": c[i],
                    "high": c[i],
                    "low": c[i],
                    "close": c[i],
                    "volume": 1e6,
                    "amount": 2e6,
                    "adj_factor": 1.0,
                }
            )
            n_rows.append(
                {
                    "trade_date": dates_tz[i],
                    "security_code": code,
                    "nav": c[i] * 0.99,
                    "iopv": c[i] * 0.995,
                }
            )
    fx_df = pd.DataFrame({"trade_date": dates_tz, "usdcny": np.linspace(7.2, 7.0, len(dates_tz))})
    inst = pd.DataFrame(
        {
            "security_code": codes,
            "listing_date": pd.Timestamp("2020-01-01"),
            "asset_class": ["bond" if c.startswith("511") else "equity" for c in codes],
            "sleeve": ["defensive" if c.startswith("511") else "qdii" for c in codes],
            "tracking_index_id": [f"I{i}" for i in range(len(codes))],
            "clone_group_id": [f"G{i}" for i in range(len(codes))],
            "settlement_cycle": ["T+0"] * len(codes),
        }
    )
    as_of_ts = pd.Timestamp(dates_naive[-1])
    ctx = _make_ctx(as_of_ts, "r3_tz_test")
    base_view = StrategyDataView(
        _price_frame=pd.DataFrame(p_rows),
        _instrument_frame=inst,
        as_of=as_of_ts,
        known_cutoff=as_of_ts + pd.Timedelta(hours=15),
    )
    tz_datasets = {"macro_fx_usdcny": fx_df, "etf_nav_iopv": pd.DataFrame(n_rows)}

    class _TzDatasetView:
        def __getattr__(self, name: str):
            return getattr(base_view, name)

        def dataset(self, name: str) -> pd.DataFrame:
            return tz_datasets[name].copy()

    view = _TzDatasetView()
    for fn, sid in ((gen_usd, "etf_usd_trend_gated"), (gen_qdii, "etf_qdii_premium_guard")):
        runtime = SimpleNamespace(
            strategy_id=sid,
            strategy_version="1.0.0",
            profile_id="test",
            runtime_spec_hash="h",
            parameters={},
            universe_id="u",
            signal_config={},
            allocation_config={},
            risk_config={},
            rebalance_config={},
            execution_config={},
            universe_config={},
            max_single_etf_weight=1.0,
            max_gross_exposure=1.0,
            min_cash_weight=0.0,
            max_positions=10,
        )
        req = StrategyRequest(runtime=runtime, context=ctx, data=view)
        res = fn(req)
        assert res is not None


def test_r4_qdii_premium_shanghai_midnight_and_mixed_sort() -> None:
    """_latest_qdii_premium normalizes via Asia/Shanghai midnight and rejects same-day NAV."""
    from etf_strategy_lab.strategies.etf_global_offensive_trend.etf_global_offensive_trend import (
        _latest_qdii_premium,
    )

    nav_df = pd.DataFrame(
        [
            # UTC 2026-01-05 16:30 == Asia/Shanghai 2026-01-06 00:30 (same day as as_of -> no NAV)
            {
                "trade_date": pd.Timestamp("2026-01-05 16:30:00+00:00"),
                "security_code": "513100.SH",
                "nav": 9.99,
                "iopv": float("nan"),
            },
            # Asia/Shanghai 2026-01-05 15:00 (prior calendar day -> eligible, delta_days == 1)
            {
                "trade_date": pd.Timestamp("2026-01-05 15:00:00+08:00"),
                "security_code": "513100.SH",
                "nav": 2.00,
                "iopv": float("nan"),
            },
        ]
    )
    prem = _latest_qdii_premium(nav_df, "513100.SH", 2.10, pd.Timestamp("2026-01-06"))
    assert prem == pytest.approx(0.05)


def test_r4_qdii_premium_guard_handles_non_numeric_nav_strings() -> None:
    """etf_qdii_premium_guard must coerce bad NAV strings safely instead of raising ValueError."""
    from etf_strategy_lab.strategies.etf_qdii_premium_guard.etf_qdii_premium_guard import (
        generate_intent as gen_qdii,
    )

    dates = pd.bdate_range("2025-01-02", periods=90)
    codes = ["513100.SH", "511010.SH"]
    p_rows, n_rows = [], []
    for code in codes:
        for i, dt in enumerate(dates):
            px = 2.0 + 0.005 * i
            p_rows.append(
                {
                    "trade_date": dt,
                    "security_code": code,
                    "open": px,
                    "high": px,
                    "low": px,
                    "close": px,
                    "volume": 1e6,
                    "amount": 2e6,
                    "adj_factor": 1.0,
                }
            )
            n_rows.append(
                {
                    "trade_date": dt,
                    "security_code": code,
                    "nav": "bad" if i == 10 else str(round(px * 0.99, 4)),
                    "iopv": px * 0.995,
                }
            )
    inst = pd.DataFrame(
        {
            "security_code": codes,
            "listing_date": pd.Timestamp("2020-01-01"),
            "asset_class": ["equity", "bond"],
            "sleeve": ["qdii", "defensive"],
            "tracking_index_id": ["I0", "I1"],
            "clone_group_id": ["G0", "G1"],
            "settlement_cycle": ["T+0", "T+0"],
        }
    )
    as_of_ts = pd.Timestamp(dates[-1])
    ctx = _make_ctx(as_of_ts, "r4_bad_nav")
    view = StrategyDataView(
        _price_frame=pd.DataFrame(p_rows),
        _instrument_frame=inst,
        as_of=as_of_ts,
        known_cutoff=as_of_ts + pd.Timedelta(hours=15),
        _dataset_frames={"etf_nav_iopv": pd.DataFrame(n_rows)},
    )
    runtime = SimpleNamespace(
        strategy_id="etf_qdii_premium_guard",
        strategy_version="1.0.0",
        profile_id="test",
        runtime_spec_hash="h",
        parameters={},
        universe_id="u",
        signal_config={},
        allocation_config={},
        risk_config={},
        rebalance_config={},
        execution_config={},
        universe_config={},
        max_single_etf_weight=1.0,
        max_gross_exposure=1.0,
        min_cash_weight=0.0,
        max_positions=10,
    )
    res = gen_qdii(StrategyRequest(runtime=runtime, context=ctx, data=view))
    assert res is not None


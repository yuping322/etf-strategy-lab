"""Minimal reproduction unit tests for ESL red-team audit regressions."""

from __future__ import annotations

import ast
import importlib.util
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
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

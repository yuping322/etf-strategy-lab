"""Unit and adversarial regression tests for orthogonal core group selector and overlays."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from etf_strategy_lab.core_guards import (
    coerce_finite_float,
    coerce_finite_int,
    project_capped_simplex,
    safe_cagr,
)
from etf_strategy_lab.overlays.overlays_v4 import (
    apply_crowding_cap_overlay,
    apply_qdii_premium_guard_filter,
    compute_capped_hrp_meta_weights,
    compute_pca_absorption_hysteresis_scale,
)
from research.select_orthogonal_core_group import (
    V3GateThresholds,
    _extract_daily_weights,
    compute_left_tail_corr,
    compute_lookthrough_overlap,
    compute_strategy_metrics,
    inspect_structural_catalog,
    load_v3_thresholds,
    main,
    run_self_check,
    select_orthogonal_groups,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _reject_json_constant(token: str) -> object:
    raise ValueError(f"non-standard JSON constant: {token}")


def test_structural_catalog_audits_all_40_strategies() -> None:
    report = inspect_structural_catalog(REPO_ROOT)
    assert report["formal_count"] == 35
    assert report["candidate_count"] >= 7
    assert report["total_strategies"] == report["formal_count"] + report["candidate_count"]
    assert report["formal_with_tailwind_etf"] >= 30
    assert report["cluster_count"] >= 4
    assert len(report["high_overlap_pairs_ge_050"]) > 0
    encoded = json.dumps(report, allow_nan=False)
    assert "orthogonal_core_selector/1.0" in encoded


def test_self_check_recovers_exact_four_orthogonal_cores() -> None:
    res = run_self_check()
    assert res["self_check_status"] == "PASS"
    assert res["groups"]["core_4"]["actual_size"] == 4
    assert set(res["groups"]["core_4"]["members"]) == {
        "core_rates_duration",
        "core_pure_commodity",
        "core_ashare_quality",
        "core_global_trend",
    }
    assert res["groups"]["core_3"]["actual_size"] == 3
    assert res["groups"]["core_4"]["max_pairwise_tail_corr"] < 0.35


def test_lookthrough_overlap_and_tail_corr_edge_cases() -> None:
    dates = pd.bdate_range("2024-01-02", periods=60)
    w_a = pd.DataFrame({"518880.SH": 0.6, "511010.SH": 0.4}, index=dates)
    w_b = pd.DataFrame({"518880.SH": 0.5, "510300.SH": 0.5}, index=dates)
    assert abs(compute_lookthrough_overlap(w_a, w_b) - 0.5) < 1e-9

    rng = np.random.default_rng(7)
    x = pd.Series(
        rng.normal(0.0, 0.01, size=200),
        index=pd.bdate_range("2023-01-02", periods=200),
    )
    assert compute_left_tail_corr(x, x) > 0.99


def test_blueprint_yaml_references_real_strategies_and_profiles() -> None:
    bp_path = REPO_ROOT / "research" / "orthogonal_core_groups.yaml"
    bp = yaml.safe_load(bp_path.read_text(encoding="utf-8"))
    assert bp["schema_version"] == "orthogonal_core_groups/1.0"
    for gname, gcfg in bp["groups"].items():
        for sleeve in gcfg["sleeves"]:
            sid = sleeve["strategy_id"]
            prof = sleeve["profile"]
            formal_prof = (
                REPO_ROOT / "src" / "etf_strategy_lab" / "strategies" / sid / "profiles" / prof
            )
            cand_prof = REPO_ROOT / "strategies_candidates" / sid / "profiles" / prof
            assert formal_prof.is_file() or cand_prof.is_file(), (
                f"{gname}: missing profile {sid}/{prof}"
            )


def test_cli_self_check_writes_strict_json(tmp_path: Path) -> None:
    out_json = tmp_path / "out.json"
    rc = main(["--self-check", "--output-json", str(out_json)])
    assert rc == 0
    parsed = json.loads(
        out_json.read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    assert parsed["self_check_status"] == "PASS"


def test_load_v3_thresholds_reads_repo_rules() -> None:
    th = load_v3_thresholds(REPO_ROOT / "config" / "etf_decision_rules" / "3.0" / "rules.yaml")
    assert abs(th.max_r_squared - 0.45) < 1e-9
    assert abs(th.tail_corr_promote - 0.35) < 1e-9
    assert abs(th.time_avg_overlap_promote - 0.50) < 1e-9
    assert abs(th.stress_overlap_promote - 0.55) < 1e-9
    assert abs(th.crowded_bucket_max_avg_weight - 0.65) < 1e-9
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2023-01-02", periods=300)
    za = rng.standard_normal(300)
    za = (za - za.mean()) / za.std(ddof=1)
    zb = rng.standard_normal(300)
    zb = (zb - zb.mean()) / zb.std(ddof=1)
    a = 0.0006 + 0.008 * za
    b = 0.0006 + 0.008 * zb
    df = pd.DataFrame({"s1": a, "s1_dup": a + rng.normal(0, 1e-4, 300), "s2": b}, index=dates)
    res = select_orthogonal_groups(df, thresholds=th, target_sizes=(2,))
    assert set(res["groups"]["core_2"]["members"]) in ({"s1", "s2"}, {"s1_dup", "s2"})


def test_overlays_and_selector_invariant_to_unsorted_and_duplicate_dates() -> None:
    dates = pd.bdate_range("2022-01-03", periods=350)
    rng = np.random.default_rng(11)
    df_sorted = pd.DataFrame(
        rng.normal(0.0005, 0.01, (350, 10)),
        index=dates,
        columns=[f"E{i}" for i in range(10)],
    )
    df_unsorted = df_sorted.sample(frac=1.0, random_state=7)

    r1 = compute_pca_absorption_hysteresis_scale(df_sorted)
    r2 = compute_pca_absorption_hysteresis_scale(df_unsorted)
    assert r1.ar_zscore == pytest.approx(r2.ar_zscore)
    assert r1.in_stress == r2.in_stress

    w1 = compute_capped_hrp_meta_weights(df_sorted.iloc[:, :4], method="hrp_dd")
    w2 = compute_capped_hrp_meta_weights(df_unsorted.iloc[:, :4], method="hrp_dd")
    assert np.allclose(w1.to_numpy(), w2.to_numpy())

    sel1 = select_orthogonal_groups(df_sorted.iloc[:, :4], target_sizes=(2, 3))
    sel2 = select_orthogonal_groups(df_unsorted.iloc[:, :4], target_sizes=(2, 3))
    assert sel1["selected_core_order"] == sel2["selected_core_order"]


def test_l0_guards_reject_nan_inf_and_bool_coercion_traps() -> None:
    with pytest.raises(ValueError):
        coerce_finite_float(True, "flag")
    with pytest.raises(ValueError):
        coerce_finite_float(float("nan"), "nan_param")
    with pytest.raises(ValueError):
        coerce_finite_int(True, "bool_int")
    with pytest.raises(ValueError):
        apply_crowding_cap_overlay({"513100.SH": 0.8}, max_tailwind_weight=float("nan"))
    with pytest.raises(ValueError):
        apply_crowding_cap_overlay(
            {"513100.SH": 0.8}, target_vol=float("nan"), realized_ann_vol=0.1
        )
    with pytest.raises(ValueError):
        apply_qdii_premium_guard_filter(
            {"513100.SH": 0.5}, {"513100.SH": 0.03}, max_buy_premium=float("nan")
        )
    with pytest.raises(ValueError):
        compute_pca_absorption_hysteresis_scale(
            pd.DataFrame(), enter_z=0.2, exit_z=0.5
        )
    with pytest.raises(ValueError):
        compute_capped_hrp_meta_weights(
            pd.DataFrame({"a": [0.01] * 20}),
            method="equal",
            single_caps={"a": float("nan")},
        )


def test_wipeout_cagr_all_nan_column_and_infeasible_simplex_cap() -> None:
    # Non-integer years (5 days / 252) with -150% return must not raise complex TypeError
    dates = pd.bdate_range("2024-01-02", periods=5)
    m = compute_strategy_metrics(pd.Series([0.01, -1.5, 0.01, 0.01, 0.01], index=dates))
    assert m["cagr"] == -1.0
    assert -1.0 <= m["mdd"] <= 0.0
    assert safe_cagr(0.0, 0.37) == -1.0

    # All-NaN strategy column is cleanly dropped and logged, strict JSON still valid
    rng = np.random.default_rng(9)
    d2 = pd.bdate_range("2023-01-02", periods=100)
    df = pd.DataFrame(
        {"bad_nan": [np.nan] * 100, "good_a": rng.normal(0.001, 0.005, 100)}, index=d2
    )
    res = select_orthogonal_groups(df, target_sizes=(2,), max_single_weight=0.40)
    assert res["selected_core_order"] == ["good_a"]
    assert any(r["action"] == "DROPPED_INSUFFICIENT_DATA" for r in res["selection_audit"])
    assert res["groups"]["core_2"]["inv_corr_weights"]["good_a"] <= 0.40 + 1e-9
    json.dumps(res, allow_nan=False)

    # Infeasible simplex cap strictly honors max_single_weight without re-inflating above cap
    proj = project_capped_simplex(
        pd.Series({"a": 0.5, "b": 0.5}), default_max_weight=0.40
    )
    assert float(proj.max()) <= 0.40 + 1e-9
    assert float(proj.sum()) == pytest.approx(0.80)


def test_market_value_holdings_and_tailwind_crowding_gate() -> None:
    dates = pd.bdate_range("2023-01-02", periods=200)
    rng = np.random.default_rng(21)
    za = rng.standard_normal(200)
    za = (za - za.mean()) / za.std(ddof=1)
    zb = rng.standard_normal(200)
    zb = (zb - zb.mean()) / zb.std(ddof=1)
    rets = pd.DataFrame(
        {"s_gold": 0.0008 + 0.008 * za, "s_nasdaq": 0.0007 + 0.008 * zb}, index=dates
    )

    # market_value column should normalize to weights cleanly
    rows_g = [{"trade_date": d, "security_code": "518880.SH", "market_value": 100.0} for d in dates]
    rows_n = [{"trade_date": d, "security_code": "513100.SH", "market_value": 100.0} for d in dates]
    h_gold = _extract_daily_weights(pd.DataFrame(rows_g))
    h_nasdaq = _extract_daily_weights(pd.DataFrame(rows_n))
    assert float(h_gold["518880.SH"].mean()) == pytest.approx(1.0)

    # Both 518880.SH (GOLD) and 513100.SH (US_CROSS_BORDER) are tailwind buckets -> 100% > 65% cap!
    bmap = {"518880.SH": "GOLD", "513100.SH": "US_CROSS_BORDER"}
    res = select_orthogonal_groups(
        rets,
        {"s_gold": h_gold, "s_nasdaq": h_nasdaq},
        bucket_map=bmap,
        thresholds=V3GateThresholds(crowded_bucket_max_avg_weight=0.65),
        target_sizes=(2,),
    )
    # Second tailwind-100% sleeve must be rejected by the combined tailwind crowding gate
    assert len(res["selected_core_order"]) == 1

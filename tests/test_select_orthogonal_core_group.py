"""Unit tests for research/select_orthogonal_core_group.py and blueprint config."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from research.select_orthogonal_core_group import (
    compute_left_tail_corr,
    compute_lookthrough_overlap,
    inspect_structural_catalog,
    load_v3_thresholds,
    main,
    run_self_check,
    select_orthogonal_groups,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_structural_catalog_audits_all_40_strategies() -> None:
    report = inspect_structural_catalog(REPO_ROOT)
    assert report["formal_count"] == 35
    assert report["candidate_count"] == 5
    assert report["total_strategies"] == 40
    assert report["formal_with_tailwind_etf"] >= 30
    assert report["cluster_count"] >= 4
    assert len(report["high_overlap_pairs_ge_050"]) > 0
    # Strict JSON serializability (no NaN/Inf)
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
    x = pd.Series(rng.normal(0.0, 0.01, size=200), index=pd.bdate_range("2023-01-02", periods=200))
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
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["self_check_status"] == "PASS"


def test_load_v3_thresholds_reads_repo_rules() -> None:
    th = load_v3_thresholds(REPO_ROOT / "config" / "etf_decision_rules" / "3.0" / "rules.yaml")
    assert abs(th.max_r_squared - 0.45) < 1e-9
    assert abs(th.tail_corr_promote - 0.35) < 1e-9
    assert abs(th.time_avg_overlap_promote - 0.50) < 1e-9
    # Verify empirical selector rejects an identical duplicate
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
    assert set(res["groups"]["core_2"]["members"]) == {"s1", "s2"} or set(
        res["groups"]["core_2"]["members"]
    ) == {"s1_dup", "s2"}

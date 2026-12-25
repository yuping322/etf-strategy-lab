"""CLI tests for research/run_v3_gate_diagnostic.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = REPO_ROOT
DIAGNOSTIC_SCRIPT = REPO_ROOT / "research" / "run_v3_gate_diagnostic.py"
RULES_V3_PATH = REPO_ROOT / "config" / "etf_decision_rules" / "3.0" / "rules.yaml"

def test_run_v3_gate_diagnostic_self_check_cli_end_to_end(tmp_path: Path) -> None:
    out_json = tmp_path / "diag.json"
    out_md = tmp_path / "diag.md"

    proc = subprocess.run(
        [
            sys.executable,
            str(DIAGNOSTIC_SCRIPT),
            "--self-check",
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    assert out_json.is_file()
    assert out_md.is_file()

    ledger = json.loads(out_json.read_text(encoding="utf-8"))
    assert ledger["mode"] == "self_check"
    assert ledger["summary"]["total"] == 3

    by_id = {c["strategy_id"]: c for c in ledger["certificates"]}
    assert by_id["cand_orthogonal_commodity_cta"]["verdict"] == "PROMOTE"
    assert by_id["cand_disguised_cgb_gold_clone"]["verdict"] == "REJECT"
    assert by_id["cand_2015_crash_blindspot"]["verdict"] == "REJECT"
    assert "STRESS_BREACH:crash_2015" in by_id["cand_2015_crash_blindspot"]["flags"]



def test_diagnostic_cli_leave_one_out_and_rules_dir(tmp_path: Path) -> None:

    ledgers = tmp_path / "ledgers"
    dates = pd.bdate_range("2019-01-02", periods=100)
    rng = np.random.default_rng(9)
    for sid, sym in (("core_a", "510300.SH"), ("core_b", "159980.SZ")):
        sdir = ledgers / sid
        sdir.mkdir(parents=True)
        pd.DataFrame(
            {"trade_date": dates, "net_return": rng.normal(0.0004, 0.006, size=len(dates))}
        ).to_csv(sdir / "daily_returns.csv", index=False)
        pd.DataFrame({"trade_date": dates, "security_code": sym, "actual_weight": 1.0}).to_csv(
            sdir / "holdings.csv", index=False
        )

    out_json = tmp_path / "out.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(DIAGNOSTIC_SCRIPT),
            "--rules",
            str(RULES_V3_PATH.parent),
            "--ledgers-dir",
            str(ledgers),
            "--core-ids",
            "core_a,core_b,missing_core",
            "--output-json",
            str(out_json),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "missing_core" in proc.stderr
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    by_id = {c["strategy_id"]: c for c in payload["certificates"]}
    # Leave-one-out: core_a must NOT compare against itself
    assert "core_a" not in by_id["core_a"]["gate_results"]["G2"]["pairwise_overlap"]
    assert "core_b" in by_id["core_a"]["gate_results"]["G2"]["pairwise_overlap"]


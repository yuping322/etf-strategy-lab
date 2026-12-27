# etf-strategy-lab

High-frequency ETF strategy research, formal strategy bundles, candidate experiments, portfolio overlays, and stress-testing suite built on top of the frozen [`etf-strategy-admission`](https://github.com/yuping322/etf-strategy-admission) engine.

## Repository Layout

- `src/etf_strategy_lab/strategies/` — 35 formal ETF strategy bundles registered via `[project.entry-points."etf_strategy_admission.intent_builders"]`
- `src/etf_strategy_lab/overlays/overlays_v4.py` — Experimental portfolio overlays & zero-leverage meta-allocators
- `strategies_candidates/` — Staged candidate strategy bundles (not registered in formal entry points)
- `research/` — 4-Gate stress suite, combo summaries, v3 gate diagnostic CLI, horse race dashboard, and JK2BT source-equivalence tooling
- `data_legacy/` — Transitional offline research data scripts scheduled to consolidate into `quant-data-platform` (`qdata`)
- `config/` — Standalone research configs (`universe_memberships.yaml`, `instrument_catalog.yaml`, `instrument_macro_buckets.yaml`, `data_catalog.yaml`, `etf_decision_rules/3.0/rules.yaml`)
- `tests/` — Strategy unit tests, candidate/overlay tests, research tool tests, and registry contract tests

## Development & Verification

```bash
uv venv --python 3.12
uv pip install --python .venv/bin/python -e ../etf-strategy-admission -e . pytest ruff mypy
.venv/bin/pytest -q
.venv/bin/ruff check src tests research data_legacy
```

## qdata v2

在项目环境执行 `python -m pip install -r requirements-qdata.txt`，安装与 `routine-lake-v2-r1` 一致的固定版本。
data_legacy 下的两个脚本使用 --engine qdata 或 ETF_LAB_DATA_ENGINE=qdata，命令行优先。--engine legacy 保留原路径。历史重建的发布时间模型只供工程回测，不能充当前瞻采集证据。

运行研究聚类脚本或完整测试前，用 `python -m pip install -e ".[research]"` 安装 SciPy。

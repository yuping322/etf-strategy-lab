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

### 受限研究接口

每个正式策略目录的 research_spec.yaml 固定父模块、卡片、数据契约和各 profile 的字节摘要。35 个目录、90 份配置各允许一个离散的 signal_step_v1 变化，仅用于离线实验。这些参数是待验证假设。策略源文件、风控、执行方式与数据需求保持冻结。QSR 的 qsr.lab 对照独立摘要清单核验，生成候选四件套到隔离目录。原版回放不一致或未取得独立准入时禁止登记。编辑任一被固定文件时，须同时复核研究声明和下游摘要。

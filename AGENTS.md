# AGENTS.md — etf-strategy-lab

## Scope

`etf-strategy-lab` is the **active iteration repository** for ETF strategies, candidate experiments, portfolio overlays, and research/stress-testing tooling.

- **Single direction of dependency**: depends on stable `etf-strategy-admission` (`strategy_api`, `portfolio.enhancements`, public CLI/API). Never copy core execution, accounting, admission, or paper runtime code into this repository.
- **Formal strategies**: live under `src/etf_strategy_lab/strategies/<strategy_id>/` and are exported via `[project.entry-points."etf_strategy_admission.intent_builders"]` in `pyproject.toml`.
- **Candidate strategies**: stay under `strategies_candidates/` and must NOT be registered as formal entry points until admitted.
- **Legacy offline data scripts**: `data_legacy/` is transitional and will consolidate into `quant-data-platform` (`qdata`). Do not add new provider scrapers here.

## Conventions

- Always pass `fill_method=None` to `.pct_change()`.
- Always pass explicit `encoding="utf-8"` to `Path.read_text()` / `Path.write_text()`.
- Do not import private internals from `etf_strategy_admission` inside formal strategy modules (only `strategy_api` and `portfolio.enhancements`).

## Required Checks Before Push

```bash
.venv/bin/ruff check src tests research data_legacy
.venv/bin/pytest -q
```

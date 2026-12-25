# data_legacy (Transitional)

These offline research data scripts were moved here from `etf-strategy-admission/scripts/` during the v3.0 repository split:

- `fetch_orthogonal_datasets_tushare.py` — Tushare Pro orthogonal ETF datasets (`etf_share_flow`, `etf_nav_premium`, `etf_option_iv_surface`, macro/valuation)
- `build_historical_pit_bundle.py` — Historical engineering-only PIT bundle builder

Both scripts are **transitional** and scheduled to consolidate into `quant-data-platform` (`qdata`). Do not add new market data acquisition pipelines here.

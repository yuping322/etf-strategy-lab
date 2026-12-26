# data_legacy (Transitional -> Consolidated into `qdata`)

Both offline research scripts now default to delegating directly to
`quant-data-platform` (`qdata.export.etf_bundle`) when `qdata` is installed
(`--engine auto|qdata|legacy`, or `ETF_LAB_DATA_ENGINE`):

- `fetch_orthogonal_datasets_tushare.py` -> `qdata export-etf-bundle sync-orthogonal`
- `build_historical_pit_bundle.py` -> `qdata export-etf-bundle build-historical-pit`

Do not add new market data acquisition pipelines here.

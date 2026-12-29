# v1

filter cross-asset ETFs in structural uptrends (close > MA120 and 5d return < +5% anti-chase gate), rank by an orthogonal blend of 50% low 60d downside semivariance, 25% 5d short-term pullback mean-reversion, and 25% 120d Sharpe ratio with max 2 ETFs per economic sleeve, inverse-downside-vol weighted and scaled to an 8% PIT covariance volatility target with residual weight parked in 5Y China Treasury Bond (511010.SH)

[策略卡](https://github.com/yuping322/etf-strategy-lab/tree/15d75487d54ac3f0737a0e7b1c220c152b5d8ddf/src/etf_strategy_lab/strategies/etf_uptrend_lowvol_pullback/strategy.yaml)

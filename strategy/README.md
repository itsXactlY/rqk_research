# RQK-QQE-VolDivergence Strategy

A bleeding-edge, simple yet profitable trading strategy combining three signal layers:

1. **Rational Quadratic Kernel (RQK)** — noise smoothing superior to EMA/Gaussian
2. **QQE (Quantitative Qualitative Estimation)** — trend following with trailing stops
3. **Volatility Divergences** — vol regime detection for entry timing

## Philosophy

Most strategies fail because they use garbage inputs (raw price → noisy indicators).
RQK as a pre-filter cleans the signal BEFORE indicators are calculated.
QQE gives trend direction with adaptive trailing stops.
Vol divergence catches the exact moment trend exhaustion begins.

## Files

- `rqk_qqe_voldivergence.pine` — TradingView Pine Script (ready to paste)
- `rqk_qqe_voldivergence.py` — Python implementation for backtesting
- `strategy_logic.md` — Detailed strategy rules and parameters

## Quick Start

1. Open TradingView → Pine Editor
2. Paste `rqk_qqe_voldivergence.pine`
3. Add to chart
4. Default params work on 1H+ timeframes

For Python backtesting:
```bash
pip install pandas numpy matplotlib
python rqk_qqe_voldivergence.py
```

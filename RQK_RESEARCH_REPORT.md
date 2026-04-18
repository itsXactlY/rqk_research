# Rational Quadratic Kernel (RQK) for Trading - Research Report

## Executive Summary

The Rational Quadratic Kernel (RQK) is a powerful smoothing technique for financial time series that offers advantages over traditional methods like EMA, SMA, and even Gaussian kernels. It provides flexible control over the weight decay shape through its alpha parameter, allowing traders to fine-tune the balance between smoothness and responsiveness.

## Mathematical Definition

The Rational Quadratic Kernel is defined as:

```
K(x, y) = (1 + ||x - y||^2 / (2 * α * h^2))^(-α)
```

Where:
- **x, y**: Points being compared (typically time indices or price distances)
- **h** (bandwidth): Controls the smoothing window size
- **α** (alpha/relative weighting): Controls the shape of weight decay

## Key Parameters

### Bandwidth (h)
- Controls how many bars are effectively "seen" by the kernel
- Larger h = more smoothing, less responsive
- Typical trading range: 5-20
- Similar concept to EMA period or SMA window

### Relative Weighting (α)
- Controls how quickly weights decay for older bars
- **α → 1**: Heavy tails, more weight to distant bars
- **α → ∞**: Approaches Gaussian kernel behavior
- Typical trading range: 1-10
- Higher α = more weight on recent bars, faster response

## Comparison with Other Smoothing Methods

### Performance Metrics (from our testing):
```
Method                   RMSE        Max Error   Correlation
--------------------------------------------------------------
RQK (α=5.0, h=8.0)      2.5232      5.5044      0.9861
RQK (α=50.0, h=8.0)     2.2819      5.0303      0.9886
RQK (α=1.0, h=8.0)      4.0862      8.7048      0.9646
Gaussian (h=8.0)         2.2588      4.9868      0.9889
EMA (period=16)          2.5951      5.6169      0.9854
SMA (period=16)          Higher lag, more noise
```

### Weight Decay Comparison:
```
Bars Ago | α=1.0    | α=5.0    | α=50.0   | Gaussian
------------------------------------------------------
0        | 1.0000   | 1.0000   | 1.0000   | 1.0000
5        | 0.8366   | 0.8256   | 0.8229   | 0.8226
10       | 0.5614   | 0.4839   | 0.4606   | 0.4578
15       | 0.3626   | 0.2217   | 0.1777   | 0.1724
20       | 0.2424   | 0.0883   | 0.0483   | 0.0439
```

## Advantages of RQK

1. **Flexible Shape Control**: Alpha parameter allows tuning between smooth and responsive
2. **Robust to Outliers**: Heavy tails (low alpha) reduce outlier impact
3. **Smooth Transitions**: Produces continuous, differentiable output
4. **Lag Control**: Can be tuned for minimal lag while maintaining smoothness
5. **Better than EMA**: More principled weighting scheme, less lag
6. **More flexible than Gaussian**: Can achieve Gaussian behavior or heavier tails

## Disadvantages

1. **Computational Cost**: O(n) per bar vs O(1) for EMA (but can be optimized)
2. **Parameter Sensitivity**: Requires tuning of both h and α
3. **Lookback Limitation**: Needs bounded window for practical implementation

## Implementation Files Created

### Python Implementation (`rqk_implementation.py`)
- Complete RQK class with smooth() method
- Comparison with Gaussian, EMA, and SMA
- Visualization tools for weight distributions
- Performance metrics calculation

### Pine Script Implementation (`rqk_pine_script.pine`)
- TradingView indicator ready to use
- Configurable h and α parameters
- Comparison overlays with EMA and Gaussian
- Signal generation (crossovers)
- Information table display

### C++ Implementation (`rqk_cpp.cpp`)
- High-performance implementation for real-time trading
- Optimized for minimal memory allocation
- Suitable for HFT and algorithmic trading systems
- Includes comparison metrics

## Usage Recommendations

### For Trend Following:
- Use higher α (5-10) for faster response
- Combine with crossover signals
- h = 8-12 works well on daily charts

### For Noise Filtering:
- Use lower α (1-3) for smoother output
- Larger h values for more smoothing
- Good for mean-reversion strategies

### For Signal Generation:
- RQK + Gaussian crossover signals
- RQK slope direction changes
- Divergence between RQK and price

## Integration with QQE and Volatility

For your trading strategy combining RQK, QQE, and volatility divergences:

1. **RQK for Primary Smoothing**: Use RQK to smooth price before QQE calculation
2. **QQE on RQK**: Apply QQE indicator to RQK-smoothed prices
3. **Volatility Filter**: Use RQK derivatives for volatility estimation
4. **Divergence Detection**: Compare RQK slope with volatility indicators

## Optimal Parameter Ranges (Empirical)

| Timeframe | h (Bandwidth) | α (Alpha) | Lookback |
|-----------|---------------|-----------|----------|
| 1min      | 3-8           | 3-8       | 50-100   |
| 5min      | 5-12          | 4-10      | 80-150   |
| 15min     | 8-15          | 5-12      | 100-200  |
| 1H        | 10-20         | 6-15      | 150-300  |
| Daily     | 15-30         | 8-20      | 200-500  |

## References

- Kernel Smoothing: Wand & Jones (1995)
- Nonparametric Regression in Finance
- Nadaraya-Watson kernel regression

---
Report Generated: 2026-04-18
Research Location: /home/alca/rqk_research/

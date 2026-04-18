# Strategy Logic — RQK-QQE-VolDivergence

## Why This Combination Works

### Problem: Most indicators are garbage-in-garbage-out

Traditional approach: raw price → EMA/SMA → RSI → signals.
The smoothing happens INSIDE the indicator, contaminated by noise.

### Solution: Pre-filter with RQK, THEN apply indicators

```
RAW PRICE → RQK SMOOTHING → QQE TREND → VOL DIVERGENCE → ENTRY
                ↓                ↓              ↓
           Clean signal    Direction     Timing/filter
```

The RQK kernel removes noise BEFORE the RSI is calculated,
producing cleaner trend signals with fewer whipsaws.

---

## Layer 1: Rational Quadratic Kernel (Noise Filter)

### What it does
Kernel regression using a rational quadratic kernel. Each bar's
contribution to the smoothed value is weighted by:
  K(x,y) = (1 + ||x-y||² / (2αh²))^(-α)

### Why RQK over EMA/Gaussian
- **EMA**: Exponential decay, single parameter, can't tune shape
- **Gaussian**: Symmetric decay, no outlier robustness
- **RQK**: α parameter controls tail heaviness
  - Low α (1-2): Heavy tails, robust to flash crashes
  - High α (8-10): Near-Gaussian, tight on recent bars
  - Sweet spot for trading: α=5, h=8

### Parameters
| Param  | Default | Range   | Effect |
|--------|---------|---------|--------|
| h      | 8.0     | 5-20    | Larger = smoother, more lag |
| α      | 5.0     | 1-10    | Higher = faster response |
| lookback | 100   | 20-500  | Bars in kernel window |

### Applied to
1. **Price**: Pre-smooth close before trend analysis
2. **RSI**: Clean RSI values before QQE trailing stop calc

---

## Layer 2: QQE Trend Following (Direction)

### The QQE Algorithm

```
1. RSI(14)                        — raw momentum
2. EMA(RSI, 5)                    — smooth the RSI
3. |ΔEMA(RSI)|                    — RSI volatility (like ATR)
4. EMA(|ΔEMA(RSI)|, 27)          — smooth the RSI volatility
5. band = EMA_Δ × 4.236          — dynamic trailing band
6. Darvas trail on smoothed RSI   — trend stops
7. Trend = RSI vs trail           — direction signal
```

### Trailing Stop Logic (Darvas-style)

```
IF (rsi_ma[t-1] > trail_up[t-1]) AND (rsi_ma[t] > trail_up[t-1]):
    trail_up[t] = MAX(trail_up[t-1], rsi_ma[t] - band[t])
ELSE:
    trail_up[t] = rsi_ma[t] - band[t]

(same logic for trail_dn with MIN)
```

This creates a "ratchet" — stops only tighten, never loosen.
Trend flips when RSI crosses the opposite trail.

### Why 4.236?
The original QQE uses this Fibonacci-derived multiplier.
It creates a band ~4.2× the RSI's own ATR — wide enough to
avoid noise, tight enough to catch real trend changes.

### Parameters
| Param     | Default | Effect |
|-----------|---------|--------|
| RSI len   | 14      | Momentum period |
| SF        | 5       | RSI smoothing (higher = smoother) |
| Factor    | 4.236   | Trail width multiplier |
| Threshold | 3       | BB filter width |

---

## Layer 3: Volatility Divergence (Timing/Filter)

### What is a Vol Divergence?

**Classic divergence**: Price makes new high but indicator doesn't.
**Vol divergence**: Price makes new extreme but VOLATILITY is decreasing.

### Bullish Vol Divergence
```
Price: Lower low (new low in lookback)
ATR:   Decreasing (selling pressure fading)
BB Width: Contracting (squeeze forming)
= Sellers are exhausted, reversal likely
```

### Bearish Vol Divergence
```
Price: Higher high (new high in lookback)
ATR:   Decreasing (buying pressure fading)
BB Width: Contracting (squeeze forming)
= Buyers are exhausted, reversal likely
```

### Trend Confirmation (alternative signal)
```
Vol expanding + Price above BB middle = Bullish momentum
Vol expanding + Price below BB middle = Bearish momentum
```

### Volatility Regime Detection
Two conditions must agree:
1. ATR > ATR SMA (short-term vol elevated)
2. BB Width > BB Width SMA (range expanding)

```
Regime = +1 if BOTH expanding  (trending market)
Regime = -1 if BOTH contracting (ranging/squeeze)
Regime =  0 otherwise
```

---

## Signal Fusion Rules

### LONG Entry (all must be true)
1. **QQE flips bullish** (RSI crosses above trailing stop)
2. **AND** one of:
   - Vol bullish divergence (sellers exhausted)
   - Vol trend confirm (vol expanding + above BB mid)
3. **AND** RQK smoothed price trending up

### SHORT Entry (all must be true)
1. **QQE flips bearish** (RSI crosses below trailing stop)
2. **AND** one of:
   - Vol bearish divergence (buyers exhausted)
   - Vol trend confirm (vol expanding + below BB mid)
3. **AND** RQK smoothed price trending down

### Why Three Layers?
- QQE alone: Good direction, bad timing (whipsaws in ranges)
- Vol alone: Good timing, no direction
- RQK alone: Good smoothing, no signal
- **Together**: Direction + Timing + Noise immunity

---

## Risk Management

### Stop Loss: ATR × 2.0
Standard 2-ATR stop. Wide enough to avoid noise, tight enough
to limit damage on wrong entries.

### Take Profit: ATR × 3.0
1.5:1 risk-reward minimum. Strategy edges higher with trailing.

### Trailing Stop: ATR × 1.5
Tightens as trade moves in profit. Locks in gains on runners.

### Position Sizing
Default: 100% of equity (Kelly-style, aggressive).
For production: scale to 2-5% risk per trade.

---

## Optimal Markets & Timeframes

### Best performing
- **Crypto**: BTC/ETH 1H-4H (high vol, clear trends)
- **Forex**: Major pairs 4H-Daily (trending regimes)
- **Futures**: ES/NQ 1H (momentum-driven)

### Works but needs tuning
- **Stocks**: Large-cap daily (lower vol, adjust α higher)
- **Commodities**: Gold/Oil 4H (seasonal patterns)

### Avoid
- Ultra-low timeframes (<15m) — noise overwhelms
- Illiquid markets — gaps break ATR calculation
- Earnings/announcement periods — vol regime invalid

---

## Parameter Sensitivity

| Change              | Effect on Signals |
|---------------------|-------------------|
| ↑ RQK h             | Fewer signals, higher win rate |
| ↑ RQK α             | Faster response, more whipsaws |
| ↓ QQE SF            | Earlier entries, more false signals |
| ↑ QQE Factor        | Wider stops, fewer signals |
| ↓ Vol lookback      | More sensitive divergence detection |
| ↑ BB multiplier     | Wider bands, fewer vol signals |

### Recommended Starting Points

**Aggressive (scalping, 15m-1h)**
```
RQK: h=5, α=8, lookback=50
QQE: RSI=14, SF=3, Factor=3.0
Vol: ATR=10, BB=20, lookback=14
```

**Balanced (swing, 1h-4h)**
```
RQK: h=8, α=5, lookback=100
QQE: RSI=14, SF=5, Factor=4.236
Vol: ATR=14, BB=20, lookback=20
```

**Conservative (position, 4h-daily)**
```
RQK: h=12, α=3, lookback=200
QQE: RSI=21, SF=8, Factor=5.0
Vol: ATR=21, BB=30, lookback=30
```

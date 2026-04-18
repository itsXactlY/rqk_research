"""
RQK-QQE-VolDivergence Strategy — Python Implementation
=====================================================

Three-layer signal fusion:
1. Rational Quadratic Kernel noise smoothing (pre-filter)
2. QQE trend following with adaptive trailing stops
3. Volatility divergence detection for entry timing

Author: Hermes Agent
License: MIT
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional, Tuple
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# ═══════════════════════════════════════════════════════════════════
# LAYER 1: RATIONAL QUADRATIC KERNEL
# ═══════════════════════════════════════════════════════════════════

def rqk_weight(dist: np.ndarray, h: float, alpha: float) -> np.ndarray:
    """RQK weight function: K(x,y) = (1 + ||x-y||² / (2αh²))^(-α)"""
    return np.power(1.0 + dist / (2.0 * alpha * h * h), -alpha)


def rqk_smooth(prices: np.ndarray, h: float = 8.0, alpha: float = 5.0,
               lookback: int = 100) -> np.ndarray:
    """
    Apply Rational Quadratic Kernel smoothing to price series.
    
    Args:
        prices: Price array
        h: Bandwidth (smoothing window scale)
        alpha: Relative weighting (decay shape)
        lookback: Number of bars to include in kernel
    
    Returns:
        Smoothed price array (same length as input)
    """
    n = len(prices)
    smoothed = np.full(n, np.nan)
    
    # Precompute weights (they only depend on distance, not price)
    indices = np.arange(lookback)
    dists = indices.astype(float) ** 2  # squared bar distance
    weights = rqk_weight(dists, h, alpha)
    weights = weights / weights.sum()
    
    for i in range(lookback - 1, n):
        window = prices[i - lookback + 1: i + 1]
        if not np.any(np.isnan(window)):
            smoothed[i] = np.dot(window, weights[::-1])  # most recent = highest weight
    
    return smoothed


# ═══════════════════════════════════════════════════════════════════
# LAYER 2: QQE TREND FOLLOWING
# ═══════════════════════════════════════════════════════════════════

@dataclass
class QQEResult:
    """QQE indicator output."""
    rsi_raw: np.ndarray         # Raw RSI values
    rsi_ma: np.ndarray          # EMA-smoothed RSI
    trail_up: np.ndarray        # Upper trailing stop (in RSI space)
    trail_dn: np.ndarray        # Lower trailing stop (in RSI space)
    trend: np.ndarray           # +1 bull, -1 bear, 0 neutral
    histogram: np.ndarray       # Normalized RSI-50 for display
    signal_buy: np.ndarray      # Boolean: trend flipped bullish
    signal_sell: np.ndarray     # Boolean: trend flipped bearish


def ema(series: np.ndarray, period: int) -> np.ndarray:
    """Exponential Moving Average."""
    alpha = 2.0 / (period + 1)
    result = np.full(len(series), np.nan)
    result[0] = series[0] if not np.isnan(series[0]) else 50.0
    
    for i in range(1, len(series)):
        if np.isnan(series[i]):
            result[i] = result[i-1]
        else:
            result[i] = alpha * series[i] + (1 - alpha) * result[i-1]
    return result


def rsi(prices: np.ndarray, period: int = 14) -> np.ndarray:
    """Relative Strength Index."""
    n = len(prices)
    rsi_vals = np.full(n, np.nan)
    
    if n < period + 1:
        return rsi_vals
    
    deltas = np.diff(prices)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    
    # Initial averages (SMA of first 'period' values)
    avg_gain = np.mean(gains[:period])
    avg_loss = np.mean(losses[:period])
    
    if avg_loss == 0:
        rsi_vals[period] = 100.0
    else:
        rs = avg_gain / avg_loss
        rsi_vals[period] = 100.0 - (100.0 / (1.0 + rs))
    
    # Wilder's smoothing
    for i in range(period, len(deltas)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        
        if avg_loss == 0:
            rsi_vals[i + 1] = 100.0
        else:
            rs = avg_gain / avg_loss
            rsi_vals[i + 1] = 100.0 - (100.0 / (1.0 + rs))
    
    return rsi_vals


def qqe(prices: np.ndarray, rsi_period: int = 14, sf: int = 5,
        qqe_factor: float = 4.236, threshold: int = 3) -> QQEResult:
    """
    QQE (Quantitative Qualitative Estimation) indicator.
    
    The QQE smooths RSI with EMA, then builds Darvas-style trailing
    stops from the smoothed RSI's volatility. Trend flips when the
    smoothed RSI crosses its own trailing band.
    
    Args:
        prices: Close prices
        rsi_period: RSI lookback (default 14)
        sf: EMA smoothing factor for RSI (default 5)
        qqe_factor: ATR multiplier for trailing band (default 4.236)
        threshold: BB threshold for histogram filter (default 3)
    
    Returns:
        QQEResult with all sub-indicators
    """
    n = len(prices)
    
    # Step 1: Raw RSI
    raw_rsi = rsi(prices, rsi_period)
    
    # Step 2: Smooth RSI with EMA
    rsi_ma = ema(raw_rsi, sf)
    
    # Step 3: RSI ATR (absolute change of smoothed RSI)
    rsi_ma_prev = np.roll(rsi_ma, 1)
    rsi_ma_prev[0] = rsi_ma[0]
    atr_rsi = np.abs(rsi_ma - rsi_ma_prev)
    
    # Step 4: Wilder's smoothing of RSI ATR
    atr_smoothed = ema(atr_rsi, rsi_period * 2 - 1)
    
    # Step 5: Dynamic trailing band
    band = atr_smoothed * qqe_factor
    
    # Step 6: Darvas-style trailing stops
    trail_up = np.full(n, np.nan)
    trail_dn = np.full(n, np.nan)
    
    for i in range(1, n):
        new_up = rsi_ma[i] - band[i]
        new_dn = rsi_ma[i] + band[i]
        
        if np.isnan(trail_up[i-1]):
            trail_up[i] = new_up
            trail_dn[i] = new_dn
        else:
            # Ratchet: only tighten, don't loosen
            if rsi_ma[i-1] > trail_up[i-1] and rsi_ma[i] > trail_up[i-1]:
                trail_up[i] = max(trail_up[i-1], new_up)
            else:
                trail_up[i] = new_up
            
            if rsi_ma[i-1] < trail_dn[i-1] and rsi_ma[i] < trail_dn[i-1]:
                trail_dn[i] = min(trail_dn[i-1], new_dn)
            else:
                trail_dn[i] = new_dn
    
    # Step 7: Trend direction
    trend = np.zeros(n, dtype=int)
    for i in range(1, n):
        if np.isnan(trail_dn[i-1]) or np.isnan(trail_up[i-1]):
            trend[i] = trend[i-1]
        elif rsi_ma[i] > trail_dn[i-1]:
            trend[i] = 1
        elif rsi_ma[i] < trail_up[i-1]:
            trend[i] = -1
        else:
            trend[i] = trend[i-1]
    
    # Step 8: Histogram
    histogram = (rsi_ma - 50.0) / 5.0  # Normalized to ±10 range
    
    # Step 9: Signal flips
    signal_buy = (trend == 1) & (np.roll(trend, 1) != 1)
    signal_sell = (trend == -1) & (np.roll(trend, 1) != -1)
    signal_buy[0] = False
    signal_sell[0] = False
    
    return QQEResult(
        rsi_raw=raw_rsi, rsi_ma=rsi_ma,
        trail_up=trail_up, trail_dn=trail_dn,
        trend=trend, histogram=histogram,
        signal_buy=signal_buy, signal_sell=signal_sell
    )


# ═══════════════════════════════════════════════════════════════════
# LAYER 3: VOLATILITY DIVERGENCE
# ═══════════════════════════════════════════════════════════════════

@dataclass
class VolDivergenceResult:
    """Volatility divergence detection output."""
    atr: np.ndarray             # ATR values
    atr_sma: np.ndarray         # ATR smoothed
    bb_width: np.ndarray        # Bollinger Band width (%)
    bb_upper: np.ndarray        # BB upper band
    bb_lower: np.ndarray        # BB lower band
    bb_basis: np.ndarray        # BB middle (SMA)
    vol_regime: np.ndarray      # +1 expanding, -1 contracting, 0 neutral
    bullish_div: np.ndarray     # Boolean: bullish vol divergence
    bearish_div: np.ndarray     # Boolean: bearish vol divergence
    trend_confirm_bull: np.ndarray  # Boolean: vol expanding + above BB mid
    trend_confirm_bear: np.ndarray  # Boolean: vol expanding + below BB mid


def true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """True Range calculation."""
    n = len(close)
    tr = np.full(n, np.nan)
    tr[0] = high[0] - low[0]
    
    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i-1])
        lc = abs(low[i] - close[i-1])
        tr[i] = max(hl, max(hc, lc))
    return tr


def sma(series: np.ndarray, period: int) -> np.ndarray:
    """Simple Moving Average with NaN handling."""
    n = len(series)
    result = np.full(n, np.nan)
    for i in range(period - 1, n):
        window = series[i - period + 1: i + 1]
        if not np.any(np.isnan(window)):
            result[i] = np.mean(window)
    return result


def stdev(series: np.ndarray, period: int) -> np.ndarray:
    """Rolling standard deviation."""
    n = len(series)
    result = np.full(n, np.nan)
    for i in range(period - 1, n):
        window = series[i - period + 1: i + 1]
        if not np.any(np.isnan(window)):
            result[i] = np.std(window, ddof=1)
    return result


def detect_vol_divergence(
    high: np.ndarray, low: np.ndarray, close: np.ndarray,
    atr_period: int = 14, bb_period: int = 20, bb_mult: float = 2.0,
    lookback: int = 20
) -> VolDivergenceResult:
    """
    Detect volatility divergences.
    
    Bullish: Price makes lower low but ATR decreasing (sellers exhausted)
    Bearish: Price makes higher high but ATR decreasing (buyers exhausted)
    
    Also detects vol expansion/contraction regime for trend confirmation.
    """
    n = len(close)
    
    # ATR
    tr = true_range(high, low, close)
    atr = ema(tr, atr_period)
    atr_sma = sma(atr, lookback)
    
    # Bollinger Bands
    bb_basis = sma(close, bb_period)
    bb_std = stdev(close, bb_period)
    bb_upper = bb_basis + bb_std * bb_mult
    bb_lower = bb_basis - bb_std * bb_mult
    bb_width = (bb_upper - bb_lower) / bb_basis * 100.0  # % width
    bb_width_sma = sma(bb_width, lookback)
    
    # Volatility regime
    vol_regime = np.zeros(n, dtype=int)
    for i in range(lookback, n):
        if not (np.isnan(atr_sma[i]) or np.isnan(bb_width_sma[i])):
            if atr[i] > atr_sma[i] and bb_width[i] > bb_width_sma[i]:
                vol_regime[i] = 1   # expanding
            elif atr[i] < atr_sma[i] and bb_width[i] < bb_width_sma[i]:
                vol_regime[i] = -1  # contracting
    
    # Price extremes over lookback
    highest_high = np.full(n, np.nan)
    lowest_low = np.full(n, np.nan)
    for i in range(lookback - 1, n):
        highest_high[i] = np.max(high[i - lookback + 1: i + 1])
        lowest_low[i] = np.min(low[i - lookback + 1: i + 1])
    
    # ATR direction
    atr_decreasing = np.zeros(n, dtype=bool)
    for i in range(1, n):
        atr_decreasing[i] = not np.isnan(atr[i]) and not np.isnan(atr[i-1]) and atr[i] < atr[i-1]
    
    # Divergences
    bullish_div = np.zeros(n, dtype=bool)
    bearish_div = np.zeros(n, dtype=bool)
    
    for i in range(lookback + 1, n):
        if np.isnan(lowest_low[i]) or np.isnan(lowest_low[i-1]):
            continue
        if np.isnan(highest_high[i]) or np.isnan(highest_high[i-1]):
            continue
        
        # Bullish: lower low + ATR decreasing + vol contracting
        price_lower_low = low[i] <= lowest_low[i-1]
        if price_lower_low and atr_decreasing[i] and vol_regime[i] == -1:
            bullish_div[i] = True
        
        # Bearish: higher high + ATR decreasing + vol contracting
        price_higher_high = high[i] >= highest_high[i-1]
        if price_higher_high and atr_decreasing[i] and vol_regime[i] == -1:
            bearish_div[i] = True
    
    # Trend confirmation: vol expanding in trend direction
    trend_confirm_bull = (vol_regime == 1) & (close > bb_basis)
    trend_confirm_bear = (vol_regime == 1) & (close < bb_basis)
    
    return VolDivergenceResult(
        atr=atr, atr_sma=atr_sma,
        bb_width=bb_width, bb_upper=bb_upper, bb_lower=bb_lower,
        bb_basis=bb_basis, vol_regime=vol_regime,
        bullish_div=bullish_div, bearish_div=bearish_div,
        trend_confirm_bull=trend_confirm_bull,
        trend_confirm_bear=trend_confirm_bear
    )


# ═══════════════════════════════════════════════════════════════════
# SIGNAL FUSION
# ═══════════════════════════════════════════════════════════════════

@dataclass
class StrategySignals:
    """Final strategy signals after three-layer fusion."""
    long_entry: np.ndarray
    short_entry: np.ndarray
    price_smoothed: np.ndarray
    qqe: QQEResult
    vol: VolDivergenceResult
    sl_long: np.ndarray
    tp_long: np.ndarray
    sl_short: np.ndarray
    tp_short: np.ndarray


def generate_signals(
    high: np.ndarray, low: np.ndarray, close: np.ndarray,
    # RQK params
    rk_h: float = 8.0, rk_alpha: float = 5.0, rk_lookback: int = 100,
    # QQE params
    qqe_rsi_period: int = 14, qqe_sf: int = 5, qqe_factor: float = 4.236,
    qqe_threshold: int = 3,
    # Vol params
    vol_atr_period: int = 14, vol_bb_period: int = 20, vol_bb_mult: float = 2.0,
    vol_lookback: int = 20,
    # Risk
    sl_atr_mult: float = 2.0, tp_atr_mult: float = 3.0
) -> StrategySignals:
    """
    Generate strategy signals from three layers.
    
    LONG when:
      1. QQE trend flips bullish
      2. Vol divergence bullish OR vol trend confirmation
      3. RQK-smoothed price trending up
    
    SHORT when:
      1. QQE trend flips bearish
      2. Vol divergence bearish OR vol trend confirmation
      3. RQK-smoothed price trending down
    """
    n = len(close)
    
    # Layer 1: RQK smoothing
    price_smoothed = rqk_smooth(close, h=rk_h, alpha=rk_alpha, lookback=rk_lookback)
    
    # Layer 2: QQE
    qqe_result = qqe(close, rsi_period=qqe_rsi_period, sf=qqe_sf,
                     qqe_factor=qqe_factor, threshold=qqe_threshold)
    
    # Layer 3: Vol divergence
    vol_result = detect_vol_divergence(
        high, low, close,
        atr_period=vol_atr_period, bb_period=vol_bb_period,
        bb_mult=vol_bb_mult, lookback=vol_lookback
    )
    
    # RQK trend filter
    rqk_bullish = np.zeros(n, dtype=bool)
    rqk_bearish = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if not np.isnan(price_smoothed[i]) and not np.isnan(price_smoothed[i-1]):
            rqk_bullish[i] = price_smoothed[i] > price_smoothed[i-1]
            rqk_bearish[i] = price_smoothed[i] < price_smoothed[i-1]
    
    # Fusion
    vol_signal_bull = vol_result.bullish_div | vol_result.trend_confirm_bull
    vol_signal_bear = vol_result.bearish_div | vol_result.trend_confirm_bear
    
    long_entry = qqe_result.signal_buy & vol_signal_bull & rqk_bullish
    short_entry = qqe_result.signal_sell & vol_signal_bear & rqk_bearish
    
    # Stop loss / Take profit levels
    atr_for_sl = ema(true_range(high, low, close), 14)
    sl_long = close - atr_for_sl * sl_atr_mult
    tp_long = close + atr_for_sl * tp_atr_mult
    sl_short = close + atr_for_sl * sl_atr_mult
    tp_short = close - atr_for_sl * tp_atr_mult
    
    return StrategySignals(
        long_entry=long_entry, short_entry=short_entry,
        price_smoothed=price_smoothed,
        qqe=qqe_result, vol=vol_result,
        sl_long=sl_long, tp_long=tp_long,
        sl_short=sl_short, tp_short=tp_short
    )


# ═══════════════════════════════════════════════════════════════════
# BACKTESTER
# ═══════════════════════════════════════════════════════════════════

@dataclass
class Trade:
    entry_bar: int
    exit_bar: int
    direction: str  # "long" or "short"
    entry_price: float
    exit_price: float
    pnl_pct: float
    reason: str  # "tp", "sl", "trail", "signal_flip"


def backtest(
    df: pd.DataFrame,
    sl_atr_mult: float = 2.0,
    tp_atr_mult: float = 3.0,
    trail_atr_mult: float = 1.5,
    commission_pct: float = 0.075,
    **signal_kwargs
) -> Tuple[pd.DataFrame, list]:
    """
    Run backtest on OHLCV DataFrame.
    
    Args:
        df: DataFrame with columns: high, low, close (and optionally open, volume)
        sl_atr_mult: Stop loss as ATR multiple
        tp_atr_mult: Take profit as ATR multiple
        trail_atr_mult: Trailing stop as ATR multiple
        commission_pct: Round-trip commission %
        **signal_kwargs: Passed to generate_signals()
    
    Returns:
        (df with signal columns added, list of Trade objects)
    """
    high = df['high'].values
    low = df['low'].values
    close = df['close'].values
    n = len(close)
    
    signals = generate_signals(high, low, close, **signal_kwargs)
    
    # Add signals to DataFrame
    df = df.copy()
    df['rqk_smoothed'] = signals.price_smoothed
    df['qqe_trend'] = signals.qqe.trend
    df['long_signal'] = signals.long_entry
    df['short_signal'] = signals.short_entry
    df['vol_bull_div'] = signals.vol.bullish_div
    df['vol_bear_div'] = signals.vol.bearish_div
    
    # Simple bar-by-bar backtest with SL/TP
    trades = []
    position = None  # None, "long", or "short"
    entry_price = 0.0
    entry_bar = 0
    sl = 0.0
    tp = 0.0
    trail_stop = 0.0
    highest_since_entry = 0.0
    lowest_since_entry = float('inf')
    atr_vals = signals.vol.atr
    
    for i in range(1, n):
        if np.isnan(atr_vals[i]):
            continue
        
        current_atr = atr_vals[i]
        
        # Check existing position
        if position == "long":
            highest_since_entry = max(highest_since_entry, high[i])
            trail_stop = highest_since_entry - current_atr * trail_atr_mult
            
            exit_reason = None
            exit_price = close[i]
            
            if low[i] <= sl:
                exit_reason = "sl"
                exit_price = sl
            elif high[i] >= tp:
                exit_reason = "tp"
                exit_price = tp
            elif low[i] <= trail_stop and trail_stop > sl:
                exit_reason = "trail"
                exit_price = trail_stop
            elif signals.short_entry[i]:
                exit_reason = "signal_flip"
                exit_price = close[i]
            
            if exit_reason:
                pnl = (exit_price / entry_price - 1) * 100 - commission_pct
                trades.append(Trade(entry_bar, i, "long", entry_price, exit_price, pnl, exit_reason))
                position = None
        
        elif position == "short":
            lowest_since_entry = min(lowest_since_entry, low[i])
            trail_stop = lowest_since_entry + current_atr * trail_atr_mult
            
            exit_reason = None
            exit_price = close[i]
            
            if high[i] >= sl:
                exit_reason = "sl"
                exit_price = sl
            elif low[i] <= tp:
                exit_reason = "tp"
                exit_price = tp
            elif high[i] >= trail_stop and trail_stop < sl:
                exit_reason = "trail"
                exit_price = trail_stop
            elif signals.long_entry[i]:
                exit_reason = "signal_flip"
                exit_price = close[i]
            
            if exit_reason:
                pnl = (entry_price / exit_price - 1) * 100 - commission_pct
                trades.append(Trade(entry_bar, i, "short", entry_price, exit_price, pnl, exit_reason))
                position = None
        
        # Enter new position
        if position is None:
            if signals.long_entry[i]:
                position = "long"
                entry_price = close[i]
                entry_bar = i
                sl = entry_price - current_atr * sl_atr_mult
                tp = entry_price + current_atr * tp_atr_mult
                highest_since_entry = high[i]
            
            elif signals.short_entry[i]:
                position = "short"
                entry_price = close[i]
                entry_bar = i
                sl = entry_price + current_atr * sl_atr_mult
                tp = entry_price - current_atr * tp_atr_mult
                lowest_since_entry = low[i]
    
    return df, trades


# ═══════════════════════════════════════════════════════════════════
# VISUALIZATION
# ═══════════════════════════════════════════════════════════════════

def plot_strategy(df: pd.DataFrame, trades: list, title: str = "RQK-QQE-VolDivergence"):
    """Plot strategy with signals and trades."""
    fig, axes = plt.subplots(3, 1, figsize=(16, 12), height_ratios=[3, 1, 1],
                              gridspec_kw={'hspace': 0.3})
    
    ax_price = axes[0]
    ax_qqe = axes[1]
    ax_vol = axes[2]
    
    # Price panel
    ax_price.plot(df.index, df['close'], color='gray', alpha=0.5, label='Close', linewidth=0.8)
    ax_price.plot(df.index, df['rqk_smoothed'], color='blue', linewidth=1.5, label='RQK Smoothed')
    
    # Entry/exit markers
    long_entries = df[df['long_signal']].index
    short_entries = df[df['short_signal']].index
    ax_price.scatter(long_entries, df.loc[long_entries, 'close'], 
                    marker='^', color='lime', s=100, zorder=5, label='Long Entry')
    ax_price.scatter(short_entries, df.loc[short_entries, 'close'],
                    marker='v', color='red', s=100, zorder=5, label='Short Entry')
    
    # Vol divergence markers
    bull_div = df[df['vol_bull_div']].index
    bear_div = df[df['vol_bear_div']].index
    ax_price.scatter(bull_div, df.loc[bull_div, 'close'],
                    marker='D', color='cyan', s=60, zorder=4, alpha=0.7, label='Bull Vol Div')
    ax_price.scatter(bear_div, df.loc[bear_div, 'close'],
                    marker='D', color='magenta', s=60, zorder=4, alpha=0.7, label='Bear Vol Div')
    
    ax_price.set_title(title, fontsize=14, fontweight='bold')
    ax_price.legend(loc='upper left', fontsize=8)
    ax_price.grid(True, alpha=0.3)
    
    # QQE histogram
    colors = ['green' if t == 1 else 'red' if t == -1 else 'gray' for t in df['qqe_trend']]
    ax_qqe.bar(df.index, df['qqe_trend'], color=colors, alpha=0.6)
    ax_qqe.axhline(0, color='gray', linestyle='--')
    ax_qqe.set_title('QQE Trend', fontsize=10)
    ax_qqe.grid(True, alpha=0.3)
    
    # Trade PnL distribution
    if trades:
        pnls = [t.pnl_pct for t in trades]
        colors_pnl = ['green' if p > 0 else 'red' for p in pnls]
        ax_vol.bar(range(len(pnls)), pnls, color=colors_pnl, alpha=0.7)
        ax_vol.axhline(0, color='gray', linestyle='--')
        ax_vol.set_title(f'Trade PnL (n={len(trades)})', fontsize=10)
        ax_vol.set_xlabel('Trade #')
        ax_vol.set_ylabel('PnL %')
    
    ax_vol.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════════
# DEMO: SYNTHETIC DATA TEST
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("RQK-QQE-VolDivergence Strategy — Backtest Demo")
    print("=" * 60)
    
    # Generate realistic synthetic data
    np.random.seed(42)
    n = 1000
    
    # Simulate price with regime changes
    prices = [100.0]
    for i in range(1, n):
        # Random regime switches
        if i % 200 < 100:
            drift = 0.0002  # mild uptrend
        else:
            drift = -0.0001  # mild downtrend
        vol = 0.015 + 0.005 * np.sin(i / 50)  # cyclical volatility
        ret = drift + vol * np.random.randn()
        prices.append(prices[-1] * (1 + ret))
    
    prices = np.array(prices)
    
    # Create OHLCV
    df = pd.DataFrame({
        'open': prices * (1 + np.random.randn(n) * 0.002),
        'high': prices * (1 + np.abs(np.random.randn(n) * 0.005)),
        'low': prices * (1 - np.abs(np.random.randn(n) * 0.005)),
        'close': prices,
        'volume': np.random.randint(1000, 10000, n)
    })
    df.index = pd.date_range('2024-01-01', periods=n, freq='1h')
    
    # Run backtest
    print("\nRunning backtest with default parameters...")
    result_df, trades = backtest(df)
    
    # Stats
    if trades:
        pnls = [t.pnl_pct for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        total_pnl = sum(pnls)
        
        print(f"\n{'='*40}")
        print(f"  Total Trades:    {len(trades)}")
        print(f"  Win Rate:        {len(wins)/len(trades)*100:.1f}%")
        print(f"  Avg Win:         {np.mean(wins):.2f}%" if wins else "  Avg Win: N/A")
        print(f"  Avg Loss:        {np.mean(losses):.2f}%" if losses else "  Avg Loss: N/A")
        print(f"  Total PnL:       {total_pnl:.2f}%")
        print(f"  Profit Factor:   {sum(wins)/abs(sum(losses)):.2f}" if losses else "  Profit Factor: N/A")
        print(f"  Max Win:         {max(pnls):.2f}%")
        print(f"  Max Loss:        {min(pnls):.2f}%")
        print(f"{'='*40}")
        
        # Exit reasons
        reasons = {}
        for t in trades:
            reasons[t.reason] = reasons.get(t.reason, 0) + 1
        print(f"\n  Exit Reasons:")
        for reason, count in sorted(reasons.items(), key=lambda x: -x[1]):
            print(f"    {reason:15s}: {count} ({count/len(trades)*100:.1f}%)")
    else:
        print("\nNo trades generated. Try adjusting parameters or increasing data length.")
    
    # Plot
    print("\nGenerating plot...")
    fig = plot_strategy(result_df, trades)
    fig.savefig('/home/alca/rqk_research/strategy/backtest_result.png', dpi=150)
    print("Plot saved to /home/alca/rqk_research/strategy/backtest_result.png")
    
    print("\nDone. Strategy is ready for live data integration.")

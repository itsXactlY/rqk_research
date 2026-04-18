"""
BTQuant Integration — RQK-QQE-VolDivergence Strategy
====================================================

Drop-in adapter for the BTQuant backtrader ecosystem.
Connects to HotSpine price feed and publishes signals
via the existing BTQuant signal publisher.

Usage:
    from rqk_btquant_adapter import RQKQQEStrategy
    # Or integrate with existing btquant_ct signal pipeline
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Any
from dataclasses import dataclass

# Import core strategy
from rqk_qqe_voldivergence import generate_signals, StrategySignals


@dataclass
class BTQuantSignal:
    """Signal compatible with BTQuant signal_publisher format."""
    symbol: str
    timeframe: str
    direction: str       # "Buy" | "Sell" | "Close"
    price: float
    timestamp: int       # Unix ms
    stop_loss: float
    take_profit: float
    confidence: float    # 0.0 - 1.0
    metadata: Dict[str, Any]


class RQKQQEAdapter:
    """
    Adapter that wraps RQK-QQE-VolDivergence for BTQuant.
    
    Feeds OHLCV data in, gets structured signals out.
    Designed for the HotSpine price feed → signal publisher pipeline.
    """
    
    def __init__(self, 
                 # RQK
                 rk_h: float = 8.0, rk_alpha: float = 5.0, rk_lookback: int = 100,
                 # QQE
                 qqe_rsi_period: int = 14, qqe_sf: int = 5, qqe_factor: float = 4.236,
                 qqe_threshold: int = 3,
                 # Vol
                 vol_atr_period: int = 14, vol_bb_period: int = 20, vol_bb_mult: float = 2.0,
                 vol_lookback: int = 20,
                 # Risk
                 sl_atr_mult: float = 2.0, tp_atr_mult: float = 3.0):
        
        self.params = {
            'rk_h': rk_h, 'rk_alpha': rk_alpha, 'rk_lookback': rk_lookback,
            'qqe_rsi_period': qqe_rsi_period, 'qqe_sf': qqe_sf, 
            'qqe_factor': qqe_factor, 'qqe_threshold': qqe_threshold,
            'vol_atr_period': vol_atr_period, 'vol_bb_period': vol_bb_period,
            'vol_bb_mult': vol_bb_mult, 'vol_lookback': vol_lookback,
            'sl_atr_mult': sl_atr_mult, 'tp_atr_mult': tp_atr_mult
        }
        
        self._buffer = pd.DataFrame()
        self._min_bars = max(rk_lookback, vol_lookback + vol_bb_period, qqe_rsi_period * 3)
    
    def update(self, ohlcv: pd.DataFrame) -> Optional[BTQuantSignal]:
        """
        Feed new OHLCV data, get signal if one fires.
        
        Args:
            ohlcv: DataFrame with columns: timestamp, open, high, low, close, volume
                   Must contain at least _min_bars rows for signal generation.
        
        Returns:
            BTQuantSignal if entry signal fires, None otherwise.
        """
        if len(ohlcv) < self._min_bars:
            return None
        
        # Run signal generation
        signals = generate_signals(
            high=ohlcv['high'].values,
            low=ohlcv['low'].values,
            close=ohlcv['close'].values,
            **self.params
        )
        
        # Check latest bar for signal
        n = len(ohlcv) - 1
        
        if signals.long_entry[n]:
            return BTQuantSignal(
                symbol="",  # filled by caller
                timeframe="",  # filled by caller
                direction="Buy",
                price=float(ohlcv['close'].iloc[n]),
                timestamp=int(ohlcv['timestamp'].iloc[n]) if 'timestamp' in ohlcv.columns else 0,
                stop_loss=float(signals.sl_long[n]),
                take_profit=float(signals.tp_long[n]),
                confidence=self._calc_confidence(signals, n, "long"),
                metadata={
                    'qqe_trend': int(signals.qqe.trend[n]),
                    'vol_regime': int(signals.vol.vol_regime[n]),
                    'vol_div': bool(signals.vol.bullish_div[n]),
                    'rqk_value': float(signals.price_smoothed[n]),
                }
            )
        
        elif signals.short_entry[n]:
            return BTQuantSignal(
                symbol="",
                timeframe="",
                direction="Sell",
                price=float(ohlcv['close'].iloc[n]),
                timestamp=int(ohlcv['timestamp'].iloc[n]) if 'timestamp' in ohlcv.columns else 0,
                stop_loss=float(signals.sl_short[n]),
                take_profit=float(signals.tp_short[n]),
                confidence=self._calc_confidence(signals, n, "short"),
                metadata={
                    'qqe_trend': int(signals.qqe.trend[n]),
                    'vol_regime': int(signals.vol.vol_regime[n]),
                    'vol_div': bool(signals.vol.bearish_div[n]),
                    'rqk_value': float(signals.price_smoothed[n]),
                }
            )
        
        return None
    
    def _calc_confidence(self, signals: StrategySignals, idx: int, direction: str) -> float:
        """
        Calculate signal confidence 0.0-1.0 based on layer agreement.
        
        Higher confidence when:
        - All 3 layers agree (RQK + QQE + Vol)
        - Vol divergence present (exhaustion signal)
        - QQE histogram extreme (strong trend)
        """
        score = 0.0
        
        if direction == "long":
            # QQE bullish = base
            score += 0.3
            # RQK trending up
            if signals.price_smoothed[idx] > signals.price_smoothed[idx - 1]:
                score += 0.2
            # Vol divergence (stronger signal than trend confirm)
            if signals.vol.bullish_div[idx]:
                score += 0.3
            elif signals.vol.trend_confirm_bull[idx]:
                score += 0.15
            # QQE histogram strength
            hist = abs(signals.qqe.histogram[idx])
            score += min(hist / 10.0, 0.2)  # up to 0.2 for strong histogram
        else:
            # QQE bearish = base
            score += 0.3
            # RQK trending down
            if signals.price_smoothed[idx] < signals.price_smoothed[idx - 1]:
                score += 0.2
            # Vol divergence
            if signals.vol.bearish_div[idx]:
                score += 0.3
            elif signals.vol.trend_confirm_bear[idx]:
                score += 0.15
            # QQE histogram
            hist = abs(signals.qqe.histogram[idx])
            score += min(hist / 10.0, 0.2)
        
        return min(score, 1.0)
    
    def get_state(self) -> Dict[str, Any]:
        """Current adapter state for monitoring."""
        return {
            'params': self.params,
            'min_bars': self._min_bars,
            'buffer_len': len(self._buffer)
        }


# ═══════════════════════════════════════════════════════════════════
# QUICK TEST WITH CCXT LIVE DATA
# ═══════════════════════════════════════════════════════════════════

def fetch_binance_ohlcv(symbol: str = "BTC/USDT", timeframe: str = "1h", 
                         limit: int = 500) -> pd.DataFrame:
    """Fetch OHLCV from Binance public API (no auth needed)."""
    import urllib.request
    import json
    
    # Convert symbol format
    binance_symbol = symbol.replace("/", "")
    tf_map = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1h", 
              "4h": "4h", "1d": "1d", "1w": "1w"}
    interval = tf_map.get(timeframe, "1h")
    
    url = f"https://api.binance.com/api/v3/klines?symbol={binance_symbol}&interval={interval}&limit={limit}"
    
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read())
    
    df = pd.DataFrame(data, columns=[
        'timestamp', 'open', 'high', 'low', 'close', 'volume',
        'close_time', 'quote_volume', 'trades', 'taker_buy_base',
        'taker_buy_quote', 'ignore'
    ])
    
    for col in ['open', 'high', 'low', 'close', 'volume']:
        df[col] = df[col].astype(float)
    
    df['timestamp'] = df['timestamp'].astype(int)
    
    return df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]


if __name__ == "__main__":
    print("=" * 60)
    print("RQK-QQE-VolDivergence — Live Data Test")
    print("=" * 60)
    
    # Fetch real BTC data
    print("\nFetching BTC/USDT 1h from Binance...")
    try:
        df = fetch_binance_ohlcv("BTC/USDT", "1h", 500)
        print(f"Got {len(df)} bars: {df['close'].iloc[0]:.2f} → {df['close'].iloc[-1]:.2f}")
        
        # Run strategy
        from rqk_qqe_voldivergence import backtest
        result_df, trades = backtest(df)
        
        if trades:
            pnls = [t.pnl_pct for t in trades]
            wins = [p for p in pnls if p > 0]
            losses = [p for p in pnls if p <= 0]
            
            print(f"\n{'='*40}")
            print(f"  BTC/USDT 1h Backtest Results")
            print(f"{'='*40}")
            print(f"  Bars:           {len(df)}")
            print(f"  Trades:         {len(trades)}")
            print(f"  Win Rate:       {len(wins)/len(trades)*100:.1f}%")
            print(f"  Avg Win:        {np.mean(wins):.2f}%" if wins else "  Avg Win: N/A")
            print(f"  Avg Loss:       {np.mean(losses):.2f}%" if losses else "  Avg Loss: N/A")
            print(f"  Total PnL:      {sum(pnls):.2f}%")
            print(f"  Profit Factor:  {sum(wins)/abs(sum(losses)):.2f}" if losses else "  Profit Factor: N/A")
            print(f"  Max Win:        {max(pnls):.2f}%")
            print(f"  Max Loss:       {min(pnls):.2f}%")
            
            reasons = {}
            for t in trades:
                reasons[t.reason] = reasons.get(t.reason, 0) + 1
            print(f"\n  Exit Reasons:")
            for reason, count in sorted(reasons.items(), key=lambda x: -x[1]):
                print(f"    {reason:15s}: {count}")
            
            # Plot
            from rqk_qqe_voldivergence import plot_strategy
            fig = plot_strategy(result_df, trades, "RQK-QQE-VolDiv — BTC/USDT 1h")
            fig.savefig('/home/alca/rqk_research/strategy/btc_1h_backtest.png', dpi=150)
            print(f"\n  Plot: /home/alca/rqk_research/strategy/btc_1h_backtest.png")
        else:
            print("\nNo trades generated on this dataset.")
    
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure you have internet access for Binance API.")
    
    # Test adapter
    print("\n" + "=" * 60)
    print("BTQuant Adapter Test")
    print("=" * 60)
    adapter = RQKQQEAdapter()
    print(f"Adapter state: {adapter.get_state()}")
    print(f"Min bars required: {adapter._min_bars}")
    print("Ready for integration with HotSpine price feed.")

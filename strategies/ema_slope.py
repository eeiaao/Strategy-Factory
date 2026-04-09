import pandas as pd
import pandas_ta as ta
import numpy as np
from typing import Dict, Any, Literal
from strategies.base_strategy import BaseStrategy
from engine.numba_indicators import ema, slope, atr
from numba import njit


@njit
def _ema_slope_signals(close, high, low, ema_length, slope_length, atr_length, threshold):
    """EMASlope signals: ema -> slope -> normalize by atr -> threshold."""
    ema_arr = ema(close, ema_length)
    slope_arr = slope(ema_arr, slope_length)
    atr_arr = atr(high, low, close, atr_length)
    n = len(close)
    sig_long = np.zeros(n, dtype=np.int8)
    sig_short = np.zeros(n, dtype=np.int8)
    for i in range(n):
        s = slope_arr[i]
        a = atr_arr[i]
        if np.isnan(s) or np.isnan(a) or a <= 0:
            continue
        norm = s / a
        if norm > threshold:
            sig_long[i] = 1
        elif norm < -threshold:
            sig_short[i] = -1
    return sig_long, sig_short


class EMASlope(BaseStrategy):
    """
    EMASlope Cartridge: A Directional strategy based on the
    Normalized Slope of the Exponential Moving Average (EMA Slope / ATR).
    """

    numba_fast_path = True

    @property
    def name(self) -> str:
        return "EMA_Slope"

    @property
    def type(self) -> Literal["Directional"]:
        return "Directional"

    @property
    def param_space(self) -> Dict[str, Dict[str, Any]]:
        return {
            "ema_length": {"type": "int", "min": 10, "max": 500},
            "slope_threshold": {"type": "float", "min": 0.0, "max": 0.08}
        }

    def generate_long_signal(self) -> pd.Series:
        normalized_slope = self._calculate_slope()
        threshold = self.params.get("slope_threshold", 0.0)

        long_signal = (normalized_slope > threshold).astype(int).fillna(0)
        return long_signal

    def generate_short_signal(self) -> pd.Series:
        normalized_slope = self._calculate_slope()
        threshold = self.params.get("slope_threshold", 0.0)

        short_signal = (normalized_slope < -threshold).astype(int) * -1
        short_signal = short_signal.fillna(0)
        return short_signal

    def generate_magnitude_signal(self) -> pd.Series:
        return pd.Series(0, index=self.df.index)

    @staticmethod
    def generate_signals_numba(close, high, low, volume, params):
        return _ema_slope_signals(
            close, high, low,
            params.get("ema_length", 50),
            params.get("slope_length", 1),
            14,
            params.get("slope_threshold", 0.0),
        )

    def _calculate_slope(self) -> pd.Series:
        ema_length = self.params.get("ema_length", 50)
        slope_length = self.params.get("slope_length", 1)
        atr_length = 14  # Fixed, not tuned

        def calc(group: pd.DataFrame) -> pd.Series:
            ema_series = ta.ema(close=group['Close'], length=ema_length)
            if ema_series is None or ema_series.empty:
                return pd.Series(0, index=group.index)

            slope_series = ta.slope(close=ema_series, length=slope_length)
            atr_series = ta.atr(high=group['High'], low=group['Low'], close=group['Close'], length=atr_length)

            if slope_series is None or slope_series.empty or atr_series is None or atr_series.empty:
                self.logger.warning(f"{self.name}: Slope or ATR calculation returned None or empty.")
                return pd.Series(0, index=group.index)

            normalized_slope = slope_series / atr_series
            return normalized_slope.replace([np.inf, -np.inf], 0).fillna(0)

        return self._run_indicator_per_symbol(calc, "_cached_slope")

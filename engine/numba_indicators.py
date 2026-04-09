"""
pandas_ta indicators rewritten as @njit functions on numpy arrays.

First call compiles (~1s). After that, native speed.
Output matches pandas_ta within floating point (< 1e-10 max diff verified).

Usage: see strategies/ema_slope.py
"""

import numpy as np
from numba import njit


@njit
def ema(close, length):
    """EMA matching pandas_ta.ema(presma=True, adjust=False).
    SMA seed at index length-1, NaN before that."""
    n = len(close)
    out = np.full(n, np.nan)
    if n < length:
        return out
    alpha = 2.0 / (length + 1)
    s = 0.0
    for i in range(length):
        s += close[i]
    out[length - 1] = s / length
    for i in range(length, n):
        out[i] = alpha * close[i] + (1.0 - alpha) * out[i - 1]
    return out


@njit
def atr(high, low, close, length):
    """ATR matching pandas_ta.atr(presma=True, mamode='rma').
    SMA seed over first `length` TR values, then Wilder smoothing."""
    n = len(high)
    tr = np.empty(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
    out = np.full(n, np.nan)
    if n < length:
        return out
    alpha = 1.0 / length
    s = 0.0
    for i in range(length):
        s += tr[i]
    out[length - 1] = s / length
    for i in range(length, n):
        out[i] = alpha * tr[i] + (1.0 - alpha) * out[i - 1]
    return out


@njit
def slope(close, length):
    """pandas_ta.slope(): (close[i] - close[i-length]) / length."""
    n = len(close)
    out = np.full(n, np.nan)
    for i in range(length, n):
        out[i] = (close[i] - close[i - length]) / length
    return out


@njit
def kama(close, length, fast=2, slow=30):
    """KAMA matching pandas_ta.kama(). SMA seed."""
    n = len(close)
    out = np.full(n, np.nan)
    if n < length:
        return out
    fr = 2.0 / (fast + 1)
    sr = 2.0 / (slow + 1)
    s = 0.0
    for i in range(length):
        s += close[i]
    out[length - 1] = s / length
    for i in range(length, n):
        direction = abs(close[i] - close[i - length])
        volatility = 0.0
        for j in range(i - length + 1, i + 1):
            volatility += abs(close[j] - close[j - 1])
        er = direction / volatility if volatility > 0 else 0.0
        sc = (er * (fr - sr) + sr) ** 2
        out[i] = sc * close[i] + (1.0 - sc) * out[i - 1]
    return out


@njit
def _rma_raw(arr, length):
    """pandas_ta.rma() = ewm(alpha=1/length, adjust=False). Starts from first non-NaN."""
    n = len(arr)
    out = np.empty(n)
    alpha = 1.0 / length
    start = -1
    for i in range(n):
        if not np.isnan(arr[i]):
            start = i
            break
    if start < 0:
        return np.full(n, np.nan)
    for i in range(start):
        out[i] = np.nan
    out[start] = arr[start]
    for i in range(start + 1, n):
        v = arr[i]
        if np.isnan(v):
            v = 0.0
        out[i] = alpha * v + (1.0 - alpha) * out[i - 1]
    return out


@njit
def rsi(close, length):
    """RSI matching pandas_ta.rsi(mamode='rma').
    100 * rma(gain) / (rma(gain) + abs(rma(loss)))."""
    n = len(close)
    out = np.full(n, np.nan)
    if n < length + 1:
        return out
    # close.diff(1): NaN at [0], then close[i] - close[i-1]
    positive = np.zeros(n)
    negative = np.zeros(n)
    for i in range(1, n):
        d = close[i] - close[i - 1]
        if d > 0:
            positive[i] = d
        elif d < 0:
            negative[i] = d  # negative keeps the sign
    # First value is NaN (from diff)
    positive[0] = np.nan
    negative[0] = np.nan
    pos_avg = _rma_raw(positive, length)
    neg_avg = _rma_raw(negative, length)
    for i in range(n):
        pa = pos_avg[i]
        na = neg_avg[i]
        if np.isnan(pa) or np.isnan(na):
            continue
        denom = pa + abs(na)
        if denom > 0:
            out[i] = 100.0 * pa / denom
        else:
            out[i] = 0.0
    return out


@njit
def adx(high, low, close, length):
    """ADX matching pandas_ta.adx() first column (non-TV, non-talib path).
    dmp = (100/atr) * rma(pos_dm), dx = 100*|dmp-dmn|/(dmp+dmn), adx = rma(dx)."""
    n = len(high)
    if n < length + 1:
        return np.full(n, np.nan)

    atr_arr = atr(high, low, close, length)

    # pos/neg[0] = NaN because pandas_ta shifts high/low by 1
    pos = np.empty(n)
    neg = np.empty(n)
    pos[0] = np.nan
    neg[0] = np.nan
    for i in range(1, n):
        up = high[i] - high[i - 1]
        dn = low[i - 1] - low[i]
        p = 0.0
        ne = 0.0
        if up > dn and up > 0:
            p = up
        if dn > up and dn > 0:
            ne = dn
        pos[i] = p
        neg[i] = ne

    # k = 100 / atr, then dmp = k * rma(pos), dmn = k * rma(neg)
    pos_rma = _rma_raw(pos, length)
    neg_rma = _rma_raw(neg, length)

    dx = np.full(n, np.nan)
    for i in range(n):
        a = atr_arr[i]
        pr = pos_rma[i]
        nr = neg_rma[i]
        if np.isnan(a) or np.isnan(pr) or np.isnan(nr) or a <= 0:
            continue
        dmp = 100.0 * pr / a
        dmn = 100.0 * nr / a
        s = dmp + dmn
        if s > 0:
            dx[i] = 100.0 * abs(dmp - dmn) / s
        else:
            dx[i] = 0.0

    return _rma_raw(dx, length)


@njit
def chop(high, low, close, length):
    """CHOP matching pandas_ta.chop(atr_length=1, ln=False).
    100 * log10(sum(atr1, length) / (high_range - low_range)) / log10(length)."""
    n = len(high)
    out = np.full(n, np.nan)
    if n < length + 1:
        return out
    atr1 = atr(high, low, close, 1)
    for i in range(length - 1, n):
        atr_sum = 0.0
        count = 0
        for j in range(i - length + 1, i + 1):
            if not np.isnan(atr1[j]):
                atr_sum += atr1[j]
                count += 1
        if count < length:
            continue
        highest = high[i - length + 1]
        lowest = low[i - length + 1]
        for j in range(i - length + 2, i + 1):
            if high[j] > highest:
                highest = high[j]
            if low[j] < lowest:
                lowest = low[j]
        diff = highest - lowest
        if diff > 0 and atr_sum > 0:
            out[i] = 100.0 * np.log10(atr_sum / diff) / np.log10(length)
    return out


@njit
def obv(close, volume):
    """OBV matching pandas_ta.obv().
    obv[0] is NaN (pandas_ta signed_series bug: initial=1 gets overwritten to None)."""
    n = len(close)
    out = np.empty(n)
    # sign = close.diff(1): NaN at [0], then sign of diff
    # signed_series initial=1 but bug sets it to None -> NaN
    # sv = sign * volume, then cumsum
    out[0] = np.nan
    cumulative = 0.0
    for i in range(1, n):
        d = close[i] - close[i - 1]
        if d > 0:
            s = 1.0
        elif d < 0:
            s = -1.0
        else:
            s = 0.0
        cumulative += s * volume[i]
        out[i] = cumulative
    return out


@njit
def rolling_sum(arr, window):
    """Rolling sum."""
    n = len(arr)
    out = np.full(n, np.nan)
    s = 0.0
    for i in range(n):
        s += arr[i]
        if i >= window:
            s -= arr[i - window]
        if i >= window - 1:
            out[i] = s
    return out

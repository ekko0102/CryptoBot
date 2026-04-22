"""
Feature engineering for ML model.
Generates technical indicators + Bitcoin cycle features from OHLCV data.
"""
import pandas as pd
import numpy as np

# Bitcoin halving dates
HALVING_DATES = [
    pd.Timestamp("2012-11-28"),
    pd.Timestamp("2016-07-09"),
    pd.Timestamp("2020-05-11"),
    pd.Timestamp("2024-04-20"),
]
HALVING_CYCLE_DAYS = 1458  # ~4 years


def add_features(df: pd.DataFrame, extended: bool = False) -> pd.DataFrame:
    df = df.copy()
    c = df["close"]
    h = df["high"]
    lo = df["low"]
    v = df["volume"]

    # ── Price momentum ────────────────────────────────────────────────────────
    for n in [1, 3, 7, 14, 30]:
        df[f"ret_{n}"] = c.pct_change(n)

    # ── Moving averages ───────────────────────────────────────────────────────
    for n in [7, 14, 21, 50, 100, 200]:
        df[f"sma_{n}"] = c.rolling(n).mean()
        df[f"ema_{n}"] = c.ewm(span=n, adjust=False).mean()

    df["sma_ratio_7_21"]   = df["sma_7"]  / df["sma_21"]
    df["sma_ratio_21_50"]  = df["sma_21"] / df["sma_50"]
    df["sma_ratio_50_200"] = df["sma_50"] / df["sma_200"]

    # Price vs moving averages
    df["price_vs_sma50"]  = c / df["sma_50"]
    df["price_vs_sma200"] = c / df["sma_200"]

    # ── RSI ───────────────────────────────────────────────────────────────────
    for period in [7, 14, 21]:
        delta = c.diff()
        gain  = delta.clip(lower=0).rolling(period).mean()
        loss  = (-delta.clip(upper=0)).rolling(period).mean()
        rs = gain / (loss + 1e-10)
        df[f"rsi_{period}"] = 100 - (100 / (1 + rs))

    # ── MACD ──────────────────────────────────────────────────────────────────
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["macd"]      = ema12 - ema26
    df["macd_sig"]  = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_sig"]
    df["macd_norm"] = df["macd"] / c  # normalise by price

    # ── Bollinger Bands ───────────────────────────────────────────────────────
    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    df["bb_upper"] = sma20 + 2 * std20
    df["bb_lower"] = sma20 - 2 * std20
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / sma20
    df["bb_pos"]   = (c - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"] + 1e-10)

    # ── ATR (volatility) ─────────────────────────────────────────────────────
    tr = pd.concat([
        h - lo,
        (h - c.shift(1)).abs(),
        (lo - c.shift(1)).abs(),
    ], axis=1).max(axis=1)
    df["atr_14"]   = tr.rolling(14).mean()
    df["atr_norm"] = df["atr_14"] / c  # normalised

    # ── Volume ────────────────────────────────────────────────────────────────
    df["vol_sma20"] = v.rolling(20).mean()
    df["vol_ratio"] = v / (df["vol_sma20"] + 1e-10)

    # ── Candlestick patterns (simple) ─────────────────────────────────────────
    df["body_size"]   = (c - df["open"]).abs() / c
    df["upper_wick"]  = (h - pd.concat([c, df["open"]], axis=1).max(axis=1)) / c
    df["lower_wick"]  = (pd.concat([c, df["open"]], axis=1).min(axis=1) - lo) / c

    # ── Bitcoin cycle features ────────────────────────────────────────────────
    # Days since last halving
    def days_since_halving(ts):
        past = [d for d in HALVING_DATES if d <= ts]
        if not past:
            return 0
        return (ts - past[-1]).days

    # Make index timezone-naive for comparison
    idx = df.index
    if idx.tz is not None:
        idx = idx.tz_localize(None)

    df["halving_days"]     = [days_since_halving(t) for t in idx]
    df["halving_cycle_pos"] = df["halving_days"] / HALVING_CYCLE_DAYS  # 0-1 within cycle
    df["halving_sin"]      = np.sin(2 * np.pi * df["halving_cycle_pos"])
    df["halving_cos"]      = np.cos(2 * np.pi * df["halving_cycle_pos"])

    # Calendar seasonality
    df["month"]      = idx.month
    df["dayofweek"]  = idx.dayofweek
    df["month_sin"]  = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"]  = np.cos(2 * np.pi * df["month"] / 12)

    if extended:
        df = add_fibonacci_features(df)
        df = add_vegas_tunnel_features(df)
        df = add_multi_timeframe_features(df)
        df = add_volume_features(df)

    return df


def add_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """Volume indicators: relative volume, OBV, multi-timeframe volume, estimated slippage."""
    v = df["volume"]
    c = df["close"]

    # 1h relative volume (already in FEATURE_COLS as vol_ratio, re-use if available)
    if "vol_ratio" not in df.columns:
        vol_sma20 = v.rolling(20).mean()
        df["vol_ratio"] = v / (vol_sma20 + 1e-10)

    # Volume momentum
    df["vol_change_3"] = v.pct_change(3).clip(-3, 3)

    # OBV (On-Balance Volume) normalised by 50-period rolling std
    obv = (np.sign(c.diff()) * v).cumsum()
    obv_std = obv.rolling(50).std()
    df["obv_norm"] = (obv - obv.rolling(50).mean()) / (obv_std + 1e-10)

    # Multi-timeframe: 4h and 1d relative volume
    v4h  = v.resample("4h").sum().reindex(df.index, method="ffill")
    v4h_avg = v4h.rolling(20).mean()
    df["vol_ratio_4h"] = v4h / (v4h_avg + 1e-10)

    v1d  = v.resample("1D").sum().reindex(df.index, method="ffill")
    v1d_avg = v1d.rolling(20).mean()
    df["vol_ratio_1d"] = v1d / (v1d_avg + 1e-10)

    # Estimated slippage proxy: low volume = higher slippage risk
    # slippage_est = 0 when vol_ratio >= 1, increases when vol is below average
    df["slippage_est"] = np.maximum(0, 1.0 / (df["vol_ratio"].clip(0.1, 10)) - 1) * 0.05

    return df


def add_fibonacci_features(df: pd.DataFrame, lookback: int = 100) -> pd.DataFrame:
    """Fibonacci retracement levels based on rolling high/low."""
    high = df["high"].rolling(lookback).max()
    low  = df["low"].rolling(lookback).min()
    rng  = high - low

    df["fib_range"]   = rng / df["close"]          # range normalised
    df["fib_pos"]     = (df["close"] - low) / (rng + 1e-10)  # 0=low 1=high

    fib_levels = {"fib_236": 0.236, "fib_382": 0.382, "fib_500": 0.500,
                  "fib_618": 0.618, "fib_786": 0.786}
    for name, ratio in fib_levels.items():
        level = low + ratio * rng
        df[f"{name}_dist"] = (df["close"] - level) / df["close"]

    # Nearest fib level distance (how close to any key level)
    dists = pd.concat([df[f"{n}_dist"].abs() for n in fib_levels], axis=1)
    df["fib_nearest_dist"] = dists.min(axis=1)
    return df


def add_vegas_tunnel_features(df: pd.DataFrame) -> pd.DataFrame:
    """Vegas Tunnel: EMA 12, 144, 169 relationship."""
    c = df["close"]
    ema12  = c.ewm(span=12,  adjust=False).mean()
    ema144 = c.ewm(span=144, adjust=False).mean()
    ema169 = c.ewm(span=169, adjust=False).mean()

    tunnel_upper = pd.concat([ema144, ema169], axis=1).max(axis=1)
    tunnel_lower = pd.concat([ema144, ema169], axis=1).min(axis=1)

    df["vegas_width"]     = (tunnel_upper - tunnel_lower) / c       # tunnel width
    df["vegas_bull"]      = (ema144 > ema169).astype(float)         # 1=bull tunnel
    df["price_vs_v_upper"] = c / (tunnel_upper + 1e-10) - 1        # above upper
    df["price_vs_v_lower"] = c / (tunnel_lower + 1e-10) - 1        # above lower
    df["ema12_vs_v_upper"] = ema12 / (tunnel_upper + 1e-10) - 1
    df["ema12_vs_v_lower"] = ema12 / (tunnel_lower + 1e-10) - 1

    # Price zone: -1=below tunnel, 0=inside, 1=above
    df["vegas_zone"] = np.where(c > tunnel_upper, 1.0,
                       np.where(c < tunnel_lower, -1.0, 0.0))
    return df


def add_multi_timeframe_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add 4h and 1d indicators, merged back to 1h via forward fill."""
    # ── 4h ───────────────────────────────────────────────────────────────────
    df4 = df[["open", "high", "low", "close", "volume"]].resample("4h").agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum"
    }).dropna()

    c4 = df4["close"]
    # RSI 14 on 4h
    d4 = c4.diff()
    g4 = d4.clip(lower=0).rolling(14).mean()
    l4 = (-d4.clip(upper=0)).rolling(14).mean()
    df4["rsi14_4h"] = 100 - (100 / (1 + g4 / (l4 + 1e-10)))
    # EMA 50/200 ratio on 4h
    df4["sma_ratio_4h"] = c4.ewm(span=50, adjust=False).mean() / (
        c4.ewm(span=200, adjust=False).mean() + 1e-10)
    # Bollinger position on 4h
    sma20_4h = c4.rolling(20).mean()
    std20_4h = c4.rolling(20).std()
    df4["bb_pos_4h"] = (c4 - (sma20_4h - 2*std20_4h)) / (4*std20_4h + 1e-10)
    # MACD on 4h (normalised)
    df4["macd_norm_4h"] = (c4.ewm(span=12, adjust=False).mean() -
                           c4.ewm(span=26, adjust=False).mean()) / (c4 + 1e-10)

    features_4h = ["rsi14_4h", "sma_ratio_4h", "bb_pos_4h", "macd_norm_4h"]
    df4_sel = df4[features_4h]
    df4_sel = df4_sel.reindex(df.index, method="ffill")
    for col in features_4h:
        df[col] = df4_sel[col]

    # ── 1D ───────────────────────────────────────────────────────────────────
    df1d = df[["open", "high", "low", "close", "volume"]].resample("1D").agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum"
    }).dropna()

    c1d = df1d["close"]
    # RSI 14 on 1d
    d1d = c1d.diff()
    g1d = d1d.clip(lower=0).rolling(14).mean()
    l1d = (-d1d.clip(upper=0)).rolling(14).mean()
    df1d["rsi14_1d"] = 100 - (100 / (1 + g1d / (l1d + 1e-10)))
    # Trend: price vs EMA200
    ema200_1d = c1d.ewm(span=200, adjust=False).mean()
    df1d["trend_1d"] = c1d / (ema200_1d + 1e-10) - 1
    # Bollinger position on 1d
    sma20_1d = c1d.rolling(20).mean()
    std20_1d = c1d.rolling(20).std()
    df1d["bb_pos_1d"] = (c1d - (sma20_1d - 2*std20_1d)) / (4*std20_1d + 1e-10)

    features_1d = ["rsi14_1d", "trend_1d", "bb_pos_1d"]
    df1d_sel = df1d[features_1d]
    df1d_sel = df1d_sel.reindex(df.index, method="ffill")
    for col in features_1d:
        df[col] = df1d_sel[col]

    return df


def make_target(df: pd.DataFrame, forward_periods: int = 24, threshold: float = 0.0) -> pd.Series:
    """
    Target: 1 if price rises > threshold in next `forward_periods` candles, else 0.
    Default: 1 if price goes up at all in next 24 hours (for 1h candles).
    """
    future_return = df["close"].shift(-forward_periods) / df["close"] - 1
    return (future_return > threshold).astype(int)


RL_EXTRA_FEATURE_COLS = [
    # Fibonacci
    "fib_range", "fib_pos",
    "fib_236_dist", "fib_382_dist", "fib_500_dist", "fib_618_dist", "fib_786_dist",
    "fib_nearest_dist",
    # Vegas Tunnel
    "vegas_width", "vegas_bull",
    "price_vs_v_upper", "price_vs_v_lower",
    "ema12_vs_v_upper", "ema12_vs_v_lower",
    "vegas_zone",
    # Multi-timeframe 4h
    "rsi14_4h", "sma_ratio_4h", "bb_pos_4h", "macd_norm_4h",
    # Multi-timeframe 1d
    "rsi14_1d", "trend_1d", "bb_pos_1d",
    # Volume
    "vol_ratio", "vol_change_3", "obv_norm",
    "vol_ratio_4h", "vol_ratio_1d",
]

FEATURE_COLS = [
    "ret_1", "ret_3", "ret_7", "ret_14", "ret_30",
    "sma_ratio_7_21", "sma_ratio_21_50", "sma_ratio_50_200",
    "price_vs_sma50", "price_vs_sma200",
    "rsi_7", "rsi_14", "rsi_21",
    "macd_norm", "macd_hist",
    "bb_width", "bb_pos",
    "atr_norm",
    "vol_ratio",
    "body_size", "upper_wick", "lower_wick",
    "halving_days", "halving_cycle_pos", "halving_sin", "halving_cos",
    "month_sin", "month_cos", "dayofweek",
]

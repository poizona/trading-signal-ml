import datetime
import numpy as np
import pandas as pd
import yfinance as yf


# =========================
# 主函数：下载数据 + 构建特征
# =========================
def compute_features(ticker: str = "OKLO",
                     start: str = "2021-01-01") -> pd.DataFrame:
    """
    下载指定股票的历史数据，并构建技术指标 / 行为特征 / 趋势与动量特征。
    返回的 df 以 Date 为 index，包含原始 OHLCV + 各类特征。
    """
    # ---- 1. 下载数据 ----
    today = datetime.date.today().strftime("%Y-%m-%d")
    df = yf.download(ticker, start=start, end=today)

    # ====== 新增：处理 MultiIndex 列 ======
    # 如果列是多层索引（如 ('Close', 'OKLO')），只取当前 ticker 这一层
    if isinstance(df.columns, pd.MultiIndex):
        # 取 level=1 的 ticker 这一层，使列变成 Price / Open / High / Low / Close / Volume
        df = df.xs(ticker, axis=1, level=1)
    # ===================================
    
    # 保证列名统一
    df = df.rename(
        columns={
            "Adj Close": "Adj_Close"
        }
    )

    # ---- 2. 基础价格 & 收益类特征 ----
    df["Return"] = df["Close"].pct_change()          # 1 日收益
    df["Return_5d"] = df["Close"].pct_change(5)      # 5 日动量
    df["Return_10d"] = df["Close"].pct_change(10)    # 10 日动量

    df["Volatility_10"] = df["Return"].rolling(10).std()
    df["Volatility_20"] = df["Return"].rolling(20).std()

    # 20 日最高/最低突破位置（趋势强度）
    df["High_20_Ratio"] = df["Close"] / df["Close"].rolling(20).max()
    df["Low_20_Ratio"] = df["Close"] / df["Close"].rolling(20).min()

    # 简单反转因子
    df["Reversal_1d"] = -df["Return"]

    # ---- 3. 移动均线（MA / SMA） ----
    df["MA_5"] = df["Close"].rolling(5).mean()
    df["MA_20"] = df["Close"].rolling(20).mean()
    df["SMA_20"] = df["Close"].rolling(20).mean()
    df["SMA_50"] = df["Close"].rolling(50).mean()
    df["SMA_200"] = df["Close"].rolling(200).mean()

    # 价格相对 20 日均线的位置（trend strength）
    df["Price_Pos_20"] = df["Close"] / df["SMA_20"]

    # 趋势 regime：50 日均线是否在 200 日之上（1=多头，0=空头）
    df["Trend_Regime"] = (df["SMA_50"] > df["SMA_200"]).astype(int)

    # ---- 4. 行为特征：涨跌 & 连续天数 & 大阴线 ----
    df["Up"] = (df["Close"] > df["Close"].shift(1)).astype(int)
    df["Down"] = (df["Close"] < df["Close"].shift(1)).astype(int)

    # 连续上涨天数
    df["Consecutive_Up"] = df["Up"] * (
        df["Up"]
        .groupby((df["Up"] != df["Up"].shift()).cumsum())
        .cumcount()
        .add(1)
    )

    # 连续下跌天数
    df["Consecutive_Down"] = df["Down"] * (
        df["Down"]
        .groupby((df["Down"] != df["Down"].shift()).cumsum())
        .cumcount()
        .add(1)
    )

    # 高波动窗口（按 20 日波动率的 80% 分位数）
    vol_threshold = df["Volatility_20"].quantile(0.8)
    df["HighVol_Flag"] = (df["Volatility_20"] > vol_threshold).astype(int)
    df["HighVol_Count_10d"] = df["HighVol_Flag"].rolling(10).sum()

    # 大阴线：Open → Close 跌幅超过 3%
    df["LargeRed"] = (
        ((df["Open"] - df["Close"]) / df["Open"] > 0.03).astype(int)
    )
    df["LargeRed_Freq_10d"] = df["LargeRed"].rolling(10).mean()

    # ---- 5. 成交量特征 ----
    if "Volume" in df.columns:
        df["Volume_Change_1d"] = df["Volume"].pct_change()
        df["Vol_Spike_20"] = df["Volume"] / df["Volume"].rolling(20).mean()
        # 量价背离：价格涨而量缩 / 价跌而量增
        df["Price_Vol_Divergence"] = df["Return"] - df["Volume_Change_1d"]

    # ---- 6. 技术指标：RSI / MACD / 布林带 ----
    # RSI(14)
    delta = df["Close"].diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    avg_gain = up.rolling(14).mean()
    avg_loss = down.rolling(14).mean()
    rs = avg_gain / avg_loss
    df["RSI_14"] = 100 - (100 / (1 + rs))

    # MACD(12, 26, 9)
    df["EMA_12"] = df["Close"].ewm(span=12, adjust=False).mean()
    df["EMA_26"] = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = df["EMA_12"] - df["EMA_26"]
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    # Bollinger Band(20, 2)
    df["BB_Mid"] = df["Close"].rolling(20).mean()
    df["BB_Std"] = df["Close"].rolling(20).std()
    df["BB_Upper"] = df["BB_Mid"] + 2 * df["BB_Std"]
    df["BB_Lower"] = df["BB_Mid"] - 2 * df["BB_Std"]
    df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / df["BB_Mid"]

    # ---- 7. 日内位置（intraday position）----
    intraday_denom = (df["High"] - df["Low"]).replace(0, np.nan)
    df["Intraday_Pos"] = (df["Close"] - df["Open"]) / intraday_denom

    # 最后统一丢掉前期 rolling 产生的大量 NaN
    df = df.dropna()

    return df


# =========================
# 统一维护的特征列表
# =========================

# 旧版 baseline：你现在论文 / 报告里已经用的那 10 个
FEATURE_COLS_BASE = [
    "MA_5",
    "MA_20",
    "Return",
    "Volatility_20",
    "Up",
    "Down",
    "Consecutive_Up",
    "Consecutive_Down",
    "HighVol_Count_10d",
    "LargeRed_Freq_10d",
]

# 扩展版：包含趋势 + 动量 + 技术指标
FEATURE_COLS_EXTENDED = FEATURE_COLS_BASE + [
    # 动量 & 波动
    "Return_5d",
    "Return_10d",
    "Volatility_10",
    "High_20_Ratio",
    "Low_20_Ratio",
    "Reversal_1d",

    # 趋势
    "SMA_20",
    "SMA_50",
    "SMA_200",
    "Price_Pos_20",
    "Trend_Regime",

    # 成交量
    "Volume_Change_1d",
    "Vol_Spike_20",
    "Price_Vol_Divergence",

    # 技术指标
    "RSI_14",
    "MACD",
    "MACD_Signal",
    "MACD_Hist",
    "BB_Width",

    # 日内
    "Intraday_Pos",
]

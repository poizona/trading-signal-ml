# features/build_features.py

import pandas as pd
import yfinance as yf

def compute_features(ticker="OKLO"):
    # 1. Download data
    df = yf.download(ticker, start="2021-01-01")

    # 2. Technical indicators
    df["MA_5"] = df["Close"].rolling(5).mean()
    df["MA_20"] = df["Close"].rolling(20).mean()
    df["Return"] = df["Close"].pct_change()
    df["Volatility_20"] = df["Return"].rolling(20).std()

    # 3. Behavioral Features
    df["Up"] = (df["Close"] > df["Close"].shift(1)).astype(int)
    df["Down"] = (df["Close"] < df["Close"].shift(1)).astype(int)

    df["Consecutive_Up"] = df["Up"] * (
        df["Up"].groupby((df["Up"] != df["Up"].shift()).cumsum()).cumcount() + 1
    )

    df["Consecutive_Down"] = df["Down"] * (
        df["Down"].groupby((df["Down"] != df["Down"].shift()).cumsum()).cumcount() + 1
    )

    vol_threshold = df["Volatility_20"].quantile(0.8)
    df["HighVol_Flag"] = (df["Volatility_20"] > vol_threshold).astype(int)
    df["HighVol_Count_10d"] = df["HighVol_Flag"].rolling(10).sum()

    df["LargeRed"] = ((df["Open"] - df["Close"]) / df["Open"] > 0.03).astype(int)
    df["LargeRed_Freq_10d"] = df["LargeRed"].rolling(10).mean()

    return df

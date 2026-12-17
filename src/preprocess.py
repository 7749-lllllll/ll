# src/preprocess.py
import pandas as pd
from src.config import SENSOR_COLS, RUL_CAP

def add_train_rul(df: pd.DataFrame) -> pd.DataFrame:
    """训练集：按发动机计算真实 RUL，并做上限截断。"""
    max_cycle = df.groupby("unit_number")["cycle"].max().rename("max_cycle")
    df = df.join(max_cycle, on="unit_number")
    df["rul"] = (df["max_cycle"] - df["cycle"]).clip(upper=RUL_CAP)
    df.drop(columns="max_cycle", inplace=True)
    return df

def fit_scaler(train_df: pd.DataFrame):
    """仅在训练集上 fit 归一化参数，杜绝数据泄露。"""
    stats = {}
    for col in SENSOR_COLS:
        stats[col] = {
            "min": train_df[col].min(),
            "max": train_df[col].max(),
        }
    return stats

def apply_scaler(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    df = df.copy()
    for col in SENSOR_COLS:
        lo, hi = stats[col]["min"], stats[col]["max"]
        if hi - lo < 1e-8:
            df[col] = 0.0
        else:
            df[col] = (df[col] - lo) / (hi - lo)
    return df
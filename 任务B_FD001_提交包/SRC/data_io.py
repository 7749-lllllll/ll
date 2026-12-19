# -*- coding: utf-8 -*-
"""数据读取与 RUL 标签构造。"""
import pandas as pd
from . import config as C


def load_train():
    df = pd.read_csv(C.DATA_DIR / "train_FD001.txt", sep=r"\s+", header=None,
                     engine="python", skipinitialspace=True)
    return df.iloc[:, :26].set_axis(C.COLUMNS, axis=1)


def load_test():
    df = pd.read_csv(C.DATA_DIR / "test_FD001.txt", sep=r"\s+", header=None,
                     engine="python", skipinitialspace=True)
    return df.iloc[:, :26].set_axis(C.COLUMNS, axis=1)


def load_true_rul():
    """读取测试集真实 RUL（仅用于 B3 最终评估）。"""
    return pd.read_csv(C.DATA_DIR / "RUL_FD001.txt", sep=r"\s+", header=None) \
             .iloc[:, 0].to_numpy(dtype=float)


def add_rul_labels(train):
    """用每台发动机自身的最大循环数构造训练标签（不需要真值文件）。

    RUL = max_cycle - cycle，并裁剪到上限 RUL_CAP。
    """
    df = train.copy()
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df["RUL"] = max_cycle - df["cycle"]
    df["RUL_cap"] = df["RUL"].clip(upper=C.RUL_CAP)
    return df

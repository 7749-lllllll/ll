# -*- coding: utf-8 -*-
"""传感器筛选（B2 的基线输入）。"""
import pandas as pd
from . import config as C


def sensor_std_table(train):
    """训练集全体上各传感器的标准差。标准差近零者不携带退化信息。"""
    return train[C.SENSOR_COLS].std()


def select_features(train, std_threshold=1e-2):
    """返回 (保留特征, 剔除特征, 标准差表)。

    剔除规则：标准差 < std_threshold 的近恒定传感器 ∪ 指导书冗余集合。
    """
    std = sensor_std_table(train)
    auto_redundant = [s for s in C.SENSOR_COLS if std[s] < std_threshold]
    drop = sorted(set(auto_redundant) | set(C.REDUNDANT_SENSORS), key=lambda s: int(s[1:]))
    keep = [s for s in C.SENSOR_COLS if s not in drop]
    return keep, drop, std


def save_stats(std, keep, drop):
    table = pd.DataFrame({
        "传感器": C.SENSOR_COLS,
        "标准差": [round(float(std[s]), 6) for s in C.SENSOR_COLS],
        "处理": ["保留" if s in keep else "剔除" for s in C.SENSOR_COLS],
    })
    path = C.OUT_DIR / "sensor_stats.csv"
    table.to_csv(path, index=False, encoding="utf-8-sig")
    return path

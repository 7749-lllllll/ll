# -*- coding: utf-8 -*-
"""B3 评估指标：RMSE 与 NASA Score。"""
import numpy as np


def rmse(y_true, y_pred):
    """均方根误差。"""
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.sqrt(np.mean(d ** 2)))


def nasa_score(y_true, y_pred):
    """NASA Score（PHM08 代价敏感指标）。

    d = 预测RUL - 真实RUL：
      d < 0（低估）: s = exp(-d/13) - 1
      d >= 0（高估）: s = exp(d/10) - 1
    高估分母更小(10<13)，指数增长更快，对高估RUL惩罚更重。

    返回 (总分, 每台发动机的分数贡献数组)。
    """
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    contrib = np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)
    return float(contrib.sum()), contrib

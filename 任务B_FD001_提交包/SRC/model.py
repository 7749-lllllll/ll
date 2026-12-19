# -*- coding: utf-8 -*-
"""任务B：按发动机划分训练/验证，训练基线模型，逐台预测测试集 RUL。"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from . import config as C
from .metrics import rmse


def split_by_unit(train):
    """B1：按发动机(unit)划分，保证同一发动机不同时出现在训练与验证两边。"""
    units = np.sort(train["unit"].unique())
    rng = np.random.default_rng(C.SEED)
    rng.shuffle(units)
    n_val = max(1, int(round(len(units) * C.VAL_RATIO)))
    val_units = set(units[:n_val].tolist())
    tr_mask = ~train["unit"].isin(val_units)
    va_mask = train["unit"].isin(val_units)
    return tr_mask, va_mask, val_units


def build_model():
    return RandomForestRegressor(
        n_estimators=C.N_ESTIMATORS, random_state=C.SEED, n_jobs=-1
    )


def train_and_predict(train, test, keep):
    """B2：训练基线模型并预测。训练标签来自 train 自身构造的 RUL_cap。"""
    tr_mask, va_mask, val_units = split_by_unit(train)

    # 在验证集上评估（按发动机划分，无跨集泄露）
    model = build_model()
    model.fit(train.loc[tr_mask, keep], train.loc[tr_mask, "RUL_cap"])
    val_pred = model.predict(train.loc[va_mask, keep])
    val_true = train.loc[va_mask, "RUL_cap"].to_numpy()
    val_rmse = rmse(val_true, val_pred)

    # 用全部训练数据重训，预测测试集每个 unit 最后一个时间步
    model_full = build_model()
    model_full.fit(train[keep], train["RUL_cap"])
    test_last = test.groupby("unit", as_index=False).tail(1).reset_index(drop=True)
    pred = np.clip(model_full.predict(test_last[keep]), 0, C.RUL_CAP)

    return {
        "unit": test_last["unit"].to_numpy(),
        "pred": pred,
        "val_rmse": val_rmse,
        "val_units": val_units,
    }


def full_input_compare(train, test, val_units):
    """对照实验：全量21传感器输入（说明全量输入为何不是最优）。"""
    tr_mask = ~train["unit"].isin(val_units)
    va_mask = train["unit"].isin(val_units)
    m = build_model()
    m.fit(train.loc[tr_mask, C.SENSOR_COLS], train.loc[tr_mask, "RUL_cap"])
    val_pred = m.predict(train.loc[va_mask, C.SENSOR_COLS])
    val_true = train.loc[va_mask, "RUL_cap"].to_numpy()
    return rmse(val_true, val_pred)

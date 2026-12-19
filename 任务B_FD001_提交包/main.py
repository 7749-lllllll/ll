# -*- coding: utf-8 -*-
"""实验四 任务B：基线模型与 RUL 预测（可直接提交版）。

运行方式（在本项目根目录执行）：
    pip install -r requirements.txt
    python main.py

程序一键完成任务B的全部三项子任务：
    B1  以发动机为单位划分训练/验证（同一发动机不跨两边）
    B2  用筛选后传感器子集建基线模型，逐台预测测试集 RUL
    B3  对照 RUL_FD001.txt 报告 RMSE 与 NASA Score

运行后结果写入 输出/ 目录，可直接用于实验报告。
"""
import numpy as np
import pandas as pd

from SRC import config as C
from SRC import data_io, features, model
from SRC.metrics import rmse, nasa_score


def run():
    C.ensure_dirs()
    print("=" * 60)
    print("实验四 任务B：FD001 基线模型与 RUL 预测")
    print("=" * 60)

    # ---------- 读取数据 ----------
    train_raw = data_io.load_train()
    test = data_io.load_test()
    train = data_io.add_rul_labels(train_raw)
    print(f"[数据] 训练集 {len(train)} 条 / {train['unit'].nunique()} 台发动机；"
          f"测试集 {len(test)} 条 / {test['unit'].nunique()} 台发动机")

    # ---------- B2 传感器筛选 ----------
    keep, drop, std = features.select_features(train)
    features.save_stats(std, keep, drop)
    print(f"[B2-筛选] 保留 {len(keep)} 个传感器: {keep}")
    print(f"[B2-筛选] 剔除 {len(drop)} 个传感器: {drop}")

    # ---------- B1 + B2 划分、建模、预测 ----------
    result = model.train_and_predict(train, test, keep)
    print(f"[B1] 按发动机划分：{100 - len(result['val_units'])} 台训练 / "
          f"{len(result['val_units'])} 台验证，同一发动机不跨两边（种子={C.SEED}）")
    print(f"[B2] 验证集 RMSE = {result['val_rmse']:.2f}")

    # 对照实验：全量21传感器（说明全量输入为何不是最优）
    full_val_rmse = model.full_input_compare(train, test, result["val_units"])
    print(f"[对照] 全量21传感器验证 RMSE = {full_val_rmse:.2f}")

    # ---------- B3 对照真值评估 ----------
    y_true = data_io.load_true_rul()
    y_pred = result["pred"]
    test_rmse = rmse(y_true, y_pred)
    score, contrib = nasa_score(y_true, y_pred)

    # 预测明细
    detail = pd.DataFrame({
        "unit": result["unit"],
        "true_RUL": y_true,
        "pred_RUL": np.round(y_pred, 2),
        "误差_pred_minus_true": np.round(y_pred - y_true, 2),
        "score贡献": np.round(contrib, 4),
    })
    detail_path = C.OUT_DIR / "prediction_detail.csv"
    detail.to_csv(detail_path, index=False, encoding="utf-8-sig")

    # 指标摘要
    n_over = int((y_pred - y_true > 0).sum())
    n_under = int((y_pred - y_true < 0).sum())
    summary = pd.DataFrame([{
        "验证RMSE": round(result["val_rmse"], 2),
        "测试RMSE": round(test_rmse, 2),
        "NASA_Score": round(score, 2),
        "高估台数": n_over,
        "低估台数": n_under,
        "保留传感器数": len(keep),
        "随机种子": C.SEED,
    }])
    summary_path = C.OUT_DIR / "metrics_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print("-" * 60)
    print(f"[B3] 测试集 RMSE   = {test_rmse:.2f}")
    print(f"[B3] NASA Score    = {score:.2f}")
    print(f"[B3] 高估 {n_over} 台 / 低估 {n_under} 台")
    print("-" * 60)
    print("输出文件：")
    print(f"  {C.OUT_DIR / 'sensor_stats.csv'}")
    print(f"  {detail_path}")
    print(f"  {summary_path}")
    print("=" * 60)


if __name__ == "__main__":
    run()

# src/evaluate.py
import numpy as np
import pandas as pd
from src.config import OUTPUT_DIR
from src.data_loader import load_fd001

def nasa_score(y_true, y_pred):
    """NASA 评分函数：滞后预测惩罚更重。"""
    d = y_pred - y_true
    score = 0.0
    for e in d:
        if e < 0:
            score += np.exp(-e / 13.0) - 1.0
        else:
            score += np.exp(e / 10.0) - 1.0
    return score

def main():
    _, _, rul_df = load_fd001()
    y_true = rul_df["rul"].values

    pred_df = pd.read_csv(OUTPUT_DIR / "blind_prediction.csv")
    y_pred = pred_df["predicted_RUL"].values

    rmse = np.sqrt(np.mean((y_pred - y_true) ** 2))
    score = nasa_score(y_true, y_pred)

    print(f"Test RMSE: {rmse:.2f}")
    print(f"NASA Score: {score:.2f}")

    # 后验分析：逐台说明高置信度大误差
    pred_df["actual_RUL"] = y_true
    pred_df["abs_error"] = np.abs(pred_df["predicted_RUL"] - y_true)
    large_err = pred_df[pred_df["abs_error"] > 20]
    print(f"\nLarge error engines (>20 cycles): {len(large_err)}")
    print(large_err[["unit_number", "predicted_RUL", "actual_RUL", "abs_error"]].head(10))

if __name__ == "__main__":
    main()
# src/predict.py
import torch
import pandas as pd
from datetime import datetime
from src.config import DEVICE, OUTPUT_DIR, WINDOW_SIZE
from src.data_loader import load_fd001
from src.preprocess import fit_scaler, apply_scaler
from src.dataset import RULWindowDataset
from src.model import RULLSTM

def main():
    train_df, test_df, _ = load_fd001()  # 不读取 rul 真值
    train_df = train_df.copy()

    # 用全部训练集 fit 归一化参数（训练阶段已确定，这里保持一致）
    stats = fit_scaler(train_df)
    test_scaled = apply_scaler(test_df, stats)

    test_ds = RULWindowDataset(test_scaled, window_size=WINDOW_SIZE, is_test=True, test_rul=None)

    model = RULLSTM().to(DEVICE)
    model.load_state_dict(torch.load(OUTPUT_DIR / "model_best.pt", map_location=DEVICE))
    model.eval()

    preds = []
    with torch.no_grad():
        for x, _ in test_ds:
            x = x.unsqueeze(0).to(DEVICE)
            pred = model(x).item()
            preds.append(max(0.0, pred))

    rows = []
    for i, p in enumerate(preds, start=1):
        rows.append({
            "unit_number": i,
            "predicted_RUL": round(p, 2),
            "confidence": "medium",
            "reason": "LSTM baseline, FD001 single-condition",
            "model_version": "v0-lstm-fd001",
            "timestamp": datetime.now().isoformat(),
        })

    out = pd.DataFrame(rows)
    out_path = OUTPUT_DIR / "blind_prediction.csv"
    out.to_csv(out_path, index=False)
    print(f"Blind prediction saved to {out_path}")
    print(out.head())

if __name__ == "__main__":
    main()
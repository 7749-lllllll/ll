# src/train.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from src.config import BATCH_SIZE, EPOCHS, LR, DEVICE, OUTPUT_DIR
from src.data_loader import load_fd001
from src.preprocess import add_train_rul, fit_scaler, apply_scaler
from src.dataset import RULWindowDataset
from src.model import RULLSTM

def main():
    train_df, _, _ = load_fd001()
    train_df = add_train_rul(train_df)

    # 按发动机划分验证集，避免同一发动机轨迹泄漏
    engine_ids = train_df["unit_number"].unique()
    train_ids, val_ids = train_test_split(engine_ids, test_size=0.15, random_state=42)

    train_part = train_df[train_df["unit_number"].isin(train_ids)]
    val_part = train_df[train_df["unit_number"].isin(val_ids)]

    # 归一化参数仅在训练部分 fit
    stats = fit_scaler(train_part)
    train_part = apply_scaler(train_part, stats)
    val_part = apply_scaler(val_part, stats)

    train_ds = RULWindowDataset(train_part)
    val_ds = RULWindowDataset(val_part)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = RULLSTM().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    best_val = float("inf")
    best_path = OUTPUT_DIR / "model_best.pt"

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * len(xb)

        train_rmse = (train_loss / len(train_ds)) ** 0.5

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                pred = model(xb)
                val_loss += criterion(pred, yb).item() * len(xb)
        val_rmse = (val_loss / len(val_ds)) ** 0.5

        if val_rmse < best_val:
            best_val = val_rmse
            torch.save(model.state_dict(), best_path)
            print(f"Epoch {epoch:3d} | train RMSE {train_rmse:.2f} | val RMSE {val_rmse:.2f} | saved")
        else:
            print(f"Epoch {epoch:3d} | train RMSE {train_rmse:.2f} | val RMSE {val_rmse:.2f}")

    print(f"Best val RMSE: {best_val:.2f}, model saved to {best_path}")

if __name__ == "__main__":
    main()
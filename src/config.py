# src/config.py
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# FD001 列名：unit_number, cycle, 3 个操作条件, 21 个传感器
COLUMNS = ["unit_number", "cycle"] + [f"op_{i}" for i in range(1, 4)] + [f"s_{i}" for i in range(1, 22)]

# 恒定传感器（FD001 标准剔除列表）
DROP_SENSORS = ["s_1", "s_5", "s_6", "s_10", "s_16", "s_18", "s_19"]
SENSOR_COLS = [f"s_{i}" for i in range(1, 22) if f"s_{i}" not in DROP_SENSORS]

# 滑动窗口
WINDOW_SIZE = 30
RUL_CAP = 125

# 训练超参
BATCH_SIZE = 64
EPOCHS = 50
LR = 0.001
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2
DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"
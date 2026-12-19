# -*- coding: utf-8 -*-
"""全局配置：路径、随机种子、模型超参数。

所有路径基于本文件位置相对解析，项目整体拷贝到任意机器后可直接运行。
"""
from pathlib import Path

# 本文件位于 <根目录>/SRC/config.py，向上一级即项目根目录
ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "数据"
OUT_DIR = ROOT / "输出"
REPORT_DIR = ROOT / "报告"

# 复现参数（随机种子固定，结果可复现）
SEED = 42
RUL_CAP = 125          # RUL 上限裁剪，抑制早期退化平缓段的标签噪声
N_ESTIMATORS = 200     # 随机森林树数
VAL_RATIO = 0.2        # 按发动机划分的验证集比例

# 26 列列名（空格分隔、无表头）
COLUMNS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]

# 指导书指出的冗余传感器（训练集标准差近零、不携带退化信息）
REDUNDANT_SENSORS = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]


def ensure_dirs():
    for d in (OUT_DIR, REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)

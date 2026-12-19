# 实验四 任务B：基线模型与 RUL 预测

NASA C-MAPSS FD001 剩余寿命（RUL）预测基线，**仅含任务B（基线模型与RUL预测）**，可直接提交。

## 一、环境依赖

Python 3.8+，依赖仅三项：

```bash
pip install -r requirements.txt
```

## 二、运行方式

在项目根目录执行一条命令即可完成全部任务B流程：

```bash
python main.py
```

程序依次完成 B1（按发动机划分）、B2（筛选特征+基线模型+逐台预测）、B3（对照真值算 RMSE/NASA Score），并把结果写入 `输出/` 目录。

## 三、目录结构

```
任务B_FD001_提交包/
├── main.py                 程序入口（一键运行）
├── requirements.txt        依赖清单
├── README.md               本说明
├── CHANGELOG.md            版本迭代记录
├── SRC/                    源代码
│   ├── config.py           配置：路径、种子、超参数
│   ├── data_io.py          数据读取与RUL标签构造
│   ├── features.py         传感器筛选
│   ├── model.py            划分/建模/预测
│   └── metrics.py          RMSE与NASA Score
├── 数据/                    train_FD001 / test_FD001 / RUL_FD001
├── 输出/                    运行后生成的结果CSV
└── 报告/                    成果报告与识别单
```

路径全部基于代码位置相对解析，整包拷贝到任意机器可直接运行。

## 四、方法与关键设定

- **随机种子**：42（固定，结果可复现）
- **B1 划分**：100台发动机按 unit 随机划分，80台训练 / 20台验证，同一发动机不跨集
- **B2 特征**：按训练集标准差剔除7个恒定/近恒定传感器（s1/s5/s6/s10/s16/s18/s19），保留14维
- **B2 模型**：随机森林回归（200棵树），训练标签 RUL=max_cycle−cycle，裁剪上限125；对每个测试发动机按最后时间步输出RUL
- **B3 指标**：RMSE；NASA Score（低估 exp(−d/13)−1，高估 exp(d/10)−1，高估惩罚更重）

## 五、运行结果

| 指标 | 数值 |
| --- | --- |
| 验证集 RMSE | 18.33 |
| 测试集 RMSE | 18.15 |
| NASA Score | 967.08 |
| 高估 / 低估 | 58 台 / 42 台 |

（数值可能因 scikit-learn 版本略有浮动。）

`输出/` 下生成：
- `sensor_stats.csv`：21个传感器标准差与保留/剔除
- `prediction_detail.csv`：100台预测明细（真值、预测、误差、Score贡献）
- `metrics_summary.csv`：指标摘要

## 六、版本与复现

`CHANGELOG.md` 记录 v0→v2 迭代轨迹（修改点、原因、验证结果），满足代码包对版本记录的要求。

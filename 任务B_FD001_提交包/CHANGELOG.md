# CHANGELOG（版本迭代轨迹）

记录规则：每个版本号对应一次可复核的迭代，注明修改点、修改原因、验证结果。

## v0 初始化

- 修改点：建立项目骨架（SRC/、数据/、输出/、报告/），添加 main.py、requirements.txt、README、.gitignore。
- 修改原因：搭建可复现的最小工程。
- 验证结果：`python main.py` 可读取数据并完成空流程。

## v1 预处理与特征筛选

- 修改点：新增 SRC/data_io.py（RUL标签构造）、SRC/features.py（传感器标准差筛选）；剔除7个恒定/近恒定传感器，保留14维。
- 修改原因：识别 s1/s5/s6/s10/s16/s18/s19 方差近零、不携带退化信息；避免全量输入引入无关噪声。
- 验证结果：输出 sensor_stats.csv，保留/剔除依据可复核。

## v2 基线模型与评估

- 修改点：新增 SRC/model.py（按unit划分 + 随机森林 + 逐台预测 + 全量对照）、SRC/metrics.py（RMSE/NASA Score）；main.py 汇总输出。
- 修改原因：建立受控基线，保证同一发动机不跨训练/验证两边，并按 NASA Score 评估代价敏感性。
- 验证结果：验证RMSE=18.33，测试RMSE=18.15，NASA Score=967.08；全量21维对照验证RMSE≈18.32，数值接近但含冗余特征。

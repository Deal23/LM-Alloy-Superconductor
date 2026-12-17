# 开发与命令

## 开发约定

数据与训练模块位于 `lmsc/`，预测和扫描位于 `lmsc/discovery/`，分析和绘图位于 `lmsc/analysis/`；共享路径由 `lmsc/paths.py` 定义。

```bash
pip install -r config/requirements.txt
python -m lmsc verify
python -m lmsc test -q
```

完整模型比较使用 `config/environment.yml`，环境名为 `lmsc`。加载 joblib 模型时使用可信、版本兼容的环境。

## 命令

| 命令（前缀 `python -m lmsc`） | 用途 | 主要产物 |
|---|---|---|
| `build` | 源表清洗、过滤、原子分数归一化 | `data/superconductors.csv` |
| `train` | 树模型比较；Optuna 调参加权 ExtraTrees，在 ExtraTrees 候选间重复分组验证，再评估留出集 | `models/`、`results/training/` |
| `predict Nb3Sn MgB2` | 化学式预测 | `results/predictions/predict_log.csv` |
| `predict --search --elements In Sn Nb` | 整数配比搜索 | `results/predictions/composition_optimization.csv` |
| `predict --phase-diagram --elements Nb Ga` | 二元/三元 Tc–组成图 | `results/predictions/phase_diagrams/` |
| `predict --analyze` | 分析预测日志；如有训练指标，一并显示 | `results/predictions/` |
| `anomaly` | OOF 残差、重复组成和新颖性诊断 | `results/training/anomaly_*` |
| `scan --bases Ga Bi In Sn` | 锚定基元素的三元扫描 | `results/predictions/phase_diagrams/base_scan/` |
| `elements` | 周期表频率图与计数表 | `results/data/` |
| `space` | 元素相空间、弦图、小提琴、矩阵 | `results/data/` |
| `screening` | 自备合金筛选表的可视化 | `results/predictions/` |
| `plot-training` | 从已保存结果重绘训练图 | `results/training/` |
| `verify` | 核对 Git 中冻结资产 SHA256 | 只读 |
| `test -q` | 核心回归测试 | 不要求模型文件 |

各研究子命令可加 `--help` 查看用法。`screening --csv2 binary.csv --csv3 ternary.csv` 分别读取二元、三元表，不要求文件名以数字开头。两表需含 `elements`（如 `Ga-In`）、`Elements`（化学式）、`calculated`（取 `yes` 行）和 `Predicted_Tc`（K）；这不是 `predict --search` 的输出格式。百分比增益仅对两表共有且二元基准大于 0 K 的元素对计算。

## 数据与实验管理

```bash
python -m lmsc build --output artifacts/superconductors.csv --audit artifacts/cleaning_audit.csv
python -m lmsc verify
```

审计的 `source_row` 是源 CSV 数据行的零基位置，不含表头。使用冻结 `source.csv` 时，临时构建的表应与 `data/superconductors.csv` 的 SHA256 一致；`verify` 校验的是清单中的原文件，不是临时输出。

读取新输出时，组成图摘要的 `n_observed_training_rows`、扫描排名的 `n_training_rows` 均改为 `n_observed_rows`：它统计整个建模表内该子体系的观测行（含重复记录和留出集），不是拟合样本数。扫描校准表保留参考值、当前预测值及误差 `error_K`，不再输出固定的 `verdict`。

训练和预测输出到 `results/`，结果保存在本地。修改数据过滤、单位策略、特征或划分后，可更新资产清单并重新训练、报告指标。

跨项目验证与数据同步见[维护清单](../../docs/MAINTENANCE.md)。

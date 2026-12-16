# LM-based-SC · 合金组成建模

- **目标**：从化学组成预测超导临界温度（Tc），搜索候选配方。
- **当前基线**：加权 ExtraTrees。支持数据构建、模型评估和组成搜索。
- **研究状态**：[2025 年论文](../JMaterSci_2025_60/)之后的在研工作，尚未发表。代码按阶段公开；当前实现不代表最终思路或结论。

[仓库总览](../README.md)

## 范围与数据

- **来源**：`JMaterSci_2025_60/data/processed/mdr_clean.csv`。
- **范围**：至少含一种金属，包括全金属合金和金属–非金属化合物。保留符合条件的纯金属。
- **筛选**：排除含 H 或 O 的组成、Tc > 2 K 的纯 Ga。特定薄膜、高压和存疑记录见[逐项说明](data/README.md)。
- **快照**：12,290 条记录，8,076 个唯一化学式，81 个元素原子分数特征。目标列为 `Tc_K`。

## 快速开始

在本项目目录运行。以下环境激活命令适用于 macOS/Linux；Windows 使用 `.venv\Scripts\activate`。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r config/requirements.txt
python -m lmsc verify
python -m lmsc test -q

# 生成独立数据表和逐行筛选记录
python -m lmsc build --output artifacts/superconductors.csv --audit artifacts/cleaning_audit.csv
```

完整模型比较、调参及已有模型的兼容环境：

```bash
mamba env create -f config/environment.yml
mamba activate lmsc

# 训练后运行预测
python -m lmsc train
python -m lmsc predict Nb3Sn MgB2 FeSe
python -m lmsc predict --search --elements In Sn Nb --components 2,3 --denominator 12 --top-k 10
python -m lmsc predict --phase-diagram --elements Ga In Ag
```

命令说明：`python -m lmsc --help`、`python -m lmsc predict --help`。训练与预测输出写入 `models/` 和 `results/`。

## 数据与预测

- 直接使用已清洗源表中的组成，不重复转换质量百分比；详见[数据说明](data/README.md)。
- 成分模型以化学组成为输入；压力、物态和制备条件可能影响 Tc。
- 树间标准差描述模型间离散程度；Tc–组成图展示预测值，区别于热力学相图。
- 模型文件保存在本地。

更多：[开发与命令](docs/development.md) · [模型](models/README.md) · [结果说明](results/README.md)

## 方法来源与许可

前期已发表工作：Chen Hua, Jing Liu. *Tree model machine learning to identify liquid metal-based alloy superconductor*. **Journal of Materials Science** 60, 11857–11877 (2025). [DOI](https://doi.org/10.1007/s10853-025-11121-z)。引用本目录的阶段性实现时，可另注明仓库提交号。

引用元数据见 [CITATION.cff](CITATION.cff)，论文实现见 [JMaterSci_2025_60](../JMaterSci_2025_60/)。代码使用 [MIT License](LICENSE)，第三方材料遵循各自许可。

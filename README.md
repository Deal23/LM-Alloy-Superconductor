# 液态金属基合金超导

用化学组成研究合金的超导临界温度（Tc）：查找已有材料记录，用树模型比较候选配比，再把选定的配方换成实验称量单。

[使用 Web 工作台](WEB-APP/README.md#快速开始) · [查看论文与数据](JMaterSci_2025_60/) · [引用](#引用)

## 仓库中的工作

| 项目 | 已有内容 |
| :--- | :--- |
| [Web 工作台](WEB-APP/) | 面向配样实验：按元素查记录、设计对照组、比较预测 Tc。可按每份总质量或一个元素的已知质量导出称量单。[查看样表](WEB-APP/docs/ga-in-sn-weighing.csv) |
| [2025 年论文资料](JMaterSci_2025_60/) | 已发表的树模型研究，包括 MDR 数据整理、候选合金筛选和 Ga–In–Sn 组成分析。[数据来源](JMaterSci_2025_60/docs/provenance/data.md)与[图表索引](JMaterSci_2025_60/docs/workflow.md)可回查论文结果。 |
| [LM-based-SC](LM-based-SC/) | 在研的后续工作，目前公开了数据筛选、模型评估和组成搜索工具。该研究尚未发表；代码按阶段公开，不与研究进度实时同步，也不代表最终思路或结论。 |

## 快速开始

在 `WEB-APP/` 目录运行 `./scripts/install.sh` 和 `./scripts/start.sh`，浏览器将打开本地工作台。Windows 对应脚本为 `scripts\install.bat` 和 `scripts\start.bat`。查样本、换算配比和导出称量单无需训练模型。

## 引用

引用已发表的方法、数据分析或结果时，使用以下论文；使用仓库中的软件或阶段性代码时，可同时注明所用版本或提交号。

Chen Hua, Jing Liu. *Tree model machine learning to identify liquid metal-based alloy superconductor*. **Journal of Materials Science** 60, 11857–11877 (2025). [DOI: 10.1007/s10853-025-11121-z](https://doi.org/10.1007/s10853-025-11121-z) · [引用元数据](CITATION.cff)

[开发指南](CONTRIBUTING.md) · [MIT 代码许可](LICENSE)；第三方数据及论文材料遵循各自许可。

# 液态金属基合金超导 · LM-Alloy-Superconductor

液态金属基合金超导研究：用树模型从化学组成预测临界温度（Tc），筛选候选配方。

| 入口 | 内容 |
| --- | --- |
| [Web 工作台](WEB-APP/) | 查材料记录、比较候选配比的 Tc，按 wt.% / at.% 导出实验称量单 |
| [建模工具](LM-based-SC/) | 数据整理、模型评估与合金配比搜索 |
| [研究资料](JMaterSci_2025_60/) | 相关论文的代码、数据和分析结果 |

**从 Web 工作台开始：** 在 `WEB-APP` 目录运行 `./scripts/install.sh` 和 `./scripts/start.sh`，打开 <http://127.0.0.1:5050>。Windows 用户见[安装说明](WEB-APP/README.md#快速开始)。

建模集也收录其他金属基超导材料作参考。组成与 Tc 不足以判断测量时的物态。参见[数据范围](LM-based-SC/data/README.md)与[含 Ga、In 的样本对照示例](WEB-APP/docs/ga-in-comparison.svg)。

**相关论文：** Chen Hua, Jing Liu. *Tree model machine learning to identify liquid metal-based alloy superconductor*. J. Mater. Sci. 60, 11857–11877 (2025). [DOI](https://doi.org/10.1007/s10853-025-11121-z) · [引用](CITATION.cff) · [开发指南](CONTRIBUTING.md)

代码采用 [MIT 许可](LICENSE)；第三方数据、论文与图像遵循各自许可。

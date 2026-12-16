# 液态金属基合金超导 · LM-Alloy-Superconductor

从合金组成研究超导临界温度（Tc）：查材料记录、比较候选配方、设计实验样品。

## 项目组成

### [`WEB-APP`](WEB-APP/) · 本地研究工作台

- **查记录**：按元素、最低 Tc 筛选材料，比较已有样本。
- **做配样**：设计梯度对照；按总质量或单个元素质量导出[称量单](WEB-APP/docs/ga-in-sn-weighing.csv)。
- **预测 Tc**：用本地模型比较候选配方。查记录和配样无需模型。

### [`LM-based-SC`](LM-based-SC/) · 在研建模工具

- **已有内容**：[数据筛选](LM-based-SC/data/README.md)、模型评估、组成搜索。
- **研究状态**：正在进行，尚未发表。
- **公开进度**：代码按阶段更新，可能滞后于研究。当前实现不代表最终思路或结论。

### [`JMaterSci_2025_60`](JMaterSci_2025_60/) · 2025 年已发表研究

- **研究内容**：树模型预测、合金筛选、Ga–In–Sn 组成分析。
- **配套资料**：[MDR 数据来源](JMaterSci_2025_60/docs/provenance/data.md)、[脚本与论文图表索引](JMaterSci_2025_60/docs/workflow.md)。

## 快速启动 Web 工作台

准备 Python 3.10+（推荐 3.12）。克隆仓库或[下载 ZIP](https://github.com/Deal23/LM-Alloy-Superconductor/archive/refs/heads/main.zip) 解压，在**仓库根目录**运行：

**macOS / Linux**

```bash
bash WEB-APP/scripts/install.sh --start
```

**Windows（PowerShell）**

```powershell
.\WEB-APP\scripts\install.bat --start
```

首次安装完成后会打开网页。以后在任意目录输入 **`lmsc`** 即可（Windows 新开终端）。快捷命令未注册或不在 PATH 时，见[启动说明](WEB-APP/README.md#快速开始)。

## 引用

Chen Hua, Jing Liu. *Tree model machine learning to identify liquid metal-based alloy superconductor*. **Journal of Materials Science** 60, 11857–11877 (2025). [DOI: 10.1007/s10853-025-11121-z](https://doi.org/10.1007/s10853-025-11121-z)

- **论文方法与结果**：使用上述引文，或下载 [CITATION.cff](CITATION.cff)。
- **软件与阶段性代码**：注明所用版本或 Git 提交号。

[开发规范](CONTRIBUTING.md) · [MIT 代码许可](LICENSE)；第三方数据及论文材料遵循各自许可。

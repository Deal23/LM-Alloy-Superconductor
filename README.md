<h1 align="center">液态金属基合金超导</h1>

<picture>
  <source media="(max-width: 600px)" srcset="docs/assets/research-workbench-small.svg">
  <img src="docs/assets/research-workbench.svg" width="100%" alt="LM-Alloy-Superconductor：从配方到转变曲线。R–T 曲线为合成演示，并非材料实测。">
</picture>

<p align="center">
  <a href="#项目组成">项目组成</a> · <a href="#快速启动-web-工作台">快速启动</a> · <a href="#工作台输出示例">输出示例</a> · <a href="#引用">引用</a>
</p>

## 项目组成

### [`WEB-APP`](WEB-APP/) · 本地研究工作台

- **查材料**：按元素和最低临界温度（Tc）筛选样本，导出记录对照图。
- **做配样**：固定每份总质量、单元素质量或[母体质量](WEB-APP/README.md#固定母体质量)，生成梯度称量单。称量后可[核对实际配比](WEB-APP/README.md#实称复核)。
- **读曲线**：导入[电阻–温度（R–T）数据](WEB-APP/README.md#电阻转变分析)，按正常态电阻的 10%、50%、90% 判据读出转变温度。从称量单记入样品后，可[叠图对比两次复测或不同样品](WEB-APP/README.md#对比两条实测曲线)，或按[实称投料配比查看 Tc50 趋势](WEB-APP/README.md#实称配比与-tc50-趋势)；整批可保存到本地续做。
- **比预测**：输入化学式或[元素质量比](WEB-APP/README.md#按元素质量比预测-tc)，用本地模型预测 Tc、批量筛选候选。新训练默认[按组成留出验证](WEB-APP/README.md#预测没训练过的配比)，可在训练集内部自动比较树参数。前三项无需模型。

### [`LM-based-SC`](LM-based-SC/) · 在研建模工具

- **工具**：[数据筛选](LM-based-SC/data/README.md)、模型评估、候选组成搜索。
- **研究状态**：尚未发表。代码按阶段公开，可能滞后于研究进展，不代表最终思路或结论。

### [`JMaterSci_2025_60`](JMaterSci_2025_60/) · 已发表研究（2025）

- **论文内容**：树模型预测合金 Tc、候选合金筛选、Ga–In–Sn 组成分析。
- **复现资料**：[MDR 数据来源](JMaterSci_2025_60/docs/provenance/data.md) · [脚本与论文图表](JMaterSci_2025_60/docs/workflow.md)

## 快速启动 Web 工作台

准备 Python 3.10+（推荐 3.12）。克隆仓库或[下载 ZIP](https://github.com/Deal23/LM-Alloy-Superconductor/archive/refs/heads/main.zip) 解压，在**仓库根目录**运行：

**macOS / Linux**

```bash
bash WEB-APP/scripts/install.sh --start
```

**Windows PowerShell**

```powershell
.\WEB-APP\scripts\install.bat --start
```

**以后启动：** 注册成功后，在任意目录输入 `lmsc`。Windows 请新开终端。[找不到命令？](WEB-APP/README.md#lmsc-不可用时)

## 工作台输出示例

| 想看什么 | 打开示例 | 如何解读 |
| :--- | :--- | :--- |
| 材料对照 | [两条含 Ga、In 的记录（SVG）](WEB-APP/docs/ga-in-comparison.svg) | 图中是数据集记录的 Tc，并非模型预测。 |
| 梯度配样 | [Ga–In–Sn 称量单（CSV）](WEB-APP/docs/ga-in-sn-weighing.csv) | 每行一份样品，按组别逐份称量。 |
| 固定母体配样 | [Ga–In 母体补 Sn（CSV）](WEB-APP/app/static/examples/ga-in-stock-demo.csv) | 每份称 8 g 的 Ga–In 母体（质量比 3:1），只需另补 2 g Sn，不重复称 Ga 和 In。 |
| 称量复核 | [Ga–In 实称录入演示（CSV）](WEB-APP/app/static/examples/ga-in-weigh-demo.csv) | 演示中 In 从计划 25 wt.% 变为 25.5 wt.%；实测 Tc 留空。 |
| 电阻转变 | [七个点的合成曲线（CSV）](WEB-APP/app/static/examples/rt-synthetic.csv) | 正常态区间选 6–8 K，50% 判据读数为 4.75 K。 |

<details>
<summary>查看工作台截图：参考温区、曲线交点与读数表</summary>

<img src="docs/assets/rt-workbench-preview.png" width="560" alt="电阻转变分析的合成演示：图中标出三个判据交点，表格列出 3.50、4.75、5.75 K。">

</details>

## 引用

> Chen Hua, Jing Liu. [Tree model machine learning to identify liquid metal-based alloy superconductor](https://doi.org/10.1007/s10853-025-11121-z). *Journal of Materials Science* **60**, 11857–11877 (2025).

论文引用信息见 [CITATION.cff](CITATION.cff)。使用软件或阶段性代码时，可另注明版本或 Git 提交号。

[MIT 代码许可](LICENSE) · 第三方数据及论文材料遵循各自许可。

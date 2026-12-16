# WEB-APP

**LMSC 0.4.1 · 液态金属基合金超导工作台**

查材料记录、设计配方无需模型。比较临界温度（Tc）使用本地模型。[仓库总览](../README.md)

## 快速开始

在 `WEB-APP/` 打开终端。需要 Python 3.10+（推荐 3.12）；首次安装默认联网下载依赖。

<details>
<summary>尚未下载？用 Git 稀疏检出工作台</summary>

```sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/Deal23/LM-Alloy-Superconductor.git
cd LM-Alloy-Superconductor
git sparse-checkout set WEB-APP
cd WEB-APP
```

</details>

**macOS / Linux：安装并启动**

```bash
bash scripts/install.sh --start
```

**Windows PowerShell：安装并启动**

```powershell
.\scripts\install.bat --start
```

- 只安装、不启动：省略 `--start`。
- 跳过快捷命令注册：加 `--no-shortcut`；若同时启动，用 `--no-shortcut --start`。
- 依赖只装进虚拟环境，不改系统 Python，无需 `sudo`。日常启动不用重装；依赖清单变化后重跑安装脚本。[系统前提、环境位置与可选 Excel 导入](docs/FILE_LOCATIONS.md#运行环境)

### 日常启动

注册成功后，在**任意目录**运行：

- `lmsc`：启动并打开 <http://127.0.0.1:5050>。若该端口已运行同一项目副本，只重新打开页面。
- `lmsc --no-browser`：启动但不打开浏览器。
- `lmsc --port 8080`：端口被其他程序或另一份工作台占用时，指定空闲端口（如 8080），不会停止原服务。
- `Ctrl+C`：在**运行服务的终端**按下，停止工作台。

### `lmsc` 不可用时

- **macOS / Linux 已注册，但 `~/.local/bin` 不在 PATH**：
  - 直接运行 `~/.local/bin/lmsc`。
  - 或在当前终端运行 `export PATH="$HOME/.local/bin:$PATH"`。需要长期生效时才将这行加入 shell 配置。
- **Windows 已注册但找不到命令**：新开终端以读取用户 PATH。
- **已有自定义或其他工具的 `lmsc`**：安装器不会覆盖它，请用项目内脚本。只有由本安装器管理的快捷命令才会更新到本次安装的目录。
- **项目内脚本**：在 `WEB-APP/` 运行 `bash scripts/start.sh`（macOS / Linux）或 `.\scripts\start.bat`（Windows），无需注册。

## 从概览页试用

- **打开材料样本馆**：默认查同时含 Ga、In 的记录。按记录的最低 Tc（K）筛选，最多选 4 条导出 [SVG 对照图](docs/ga-in-comparison.svg)。
- **制定配样计划**：输入 2–6 种元素的质量百分比（wt.%）或原子百分比（at.%），导出逐份称量单。[Ga–In–Sn 示例（CSV）](docs/ga-in-sn-weighing.csv) · [配比来源（第 2 行）](../JMaterSci_2025_60/data/inputs/alloy_prediction.csv)
- **Ga–In 算例**（Ga / In = 75 / 25 wt.%）：
  - 固定每份总质量 10.00 g：称 Ga 7.50 g、In 2.50 g。
  - 固定每份 Ga 7.50 g，把 In 调到 27 wt.%：称 In 约 2.7740 g，总质量约 10.2740 g。
- **快速预测 Tc**：输入化学式（如 `Nb3Sn`）。没有模型时，先点「模型与训练 → 训练默认 ET」。预测不能判定物态或超导性。[模型与结果](docs/FILE_LOCATIONS.md#模型与结果)

## 数据与论文

- [LM-based-SC](../LM-based-SC/README.md)：在研，尚未发表。公开代码按阶段更新，不代表最终结论。工作台的[内置数据副本](data/README.md)含 12,290 条记录。
- [JMaterSci_2025_60](../JMaterSci_2025_60/README.md)：已发表论文的复现资料。Chen Hua、Jing Liu，*Journal of Materials Science*（2025）。[论文 DOI: 10.1007/s10853-025-11121-z](https://doi.org/10.1007/s10853-025-11121-z) · [引用元数据](CITATION.cff)
- [文件位置与更新迁移](docs/FILE_LOCATIONS.md) · [开发指南](../CONTRIBUTING.md) · [MIT 代码许可](LICENSE)；第三方材料遵循各自许可。

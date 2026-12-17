# WEB-APP 文件位置

以下项目内路径相对于 `WEB-APP/`；运行目录按需创建。[安装与启动](../README.md#快速开始)

## 项目文件

| 路径 | 用途 |
| --- | --- |
| `run.py`、`app/` | 服务入口、API 与页面 |
| `ml/`、`utils/` | 训练、预测、筛选与配方换算；`utils/atomic_masses.csv` 为冻结原子量表（periodictable 2.1.0） |
| `scripts/install.*`、`scripts/start.*` | 安装和启动入口，共用 [scripts/bootstrap.py](../scripts/bootstrap.py)；基础依赖见 [requirements.txt](../requirements.txt) |
| `data/superconductors.csv` | [LM-based-SC](../../LM-based-SC/README.md) 建模表的[冻结副本](../data/README.md)；无需相邻项目即可使用 |
| `data/uploads/` | 上传的数据与 `datasets.json` 索引 |
| `ml/models/` | 本地模型、特征列表、指标与训练元数据 |
| `results/predictions/`、`results/phase/` | 筛选结果及任务日志、成分图预测网格 |
| `results/logs/app.log` | 自动轮转的服务日志 |
| `app/static/examples/` | 合成 R–T 输入（K、Ω）、Ga–In 单质或母合金投料复核示例，均非实验数据 |
| 浏览器下载目录 | `.lmsc.json` 保存整批准备用量、实称、已记入的原始 R–T 曲线和参考温区，可重新打开；称量 CSV、样本对照图、单曲线摘要、双曲线判据对比和配比–Tc50 趋势 CSV 用于分享，不是批次备份。实验记录不写入训练集 |

## 运行环境

需要 Python 3.10+（推荐 3.12）。

- macOS / Linux：需要 Bash、`python3` 和可用的 `venv`、`ensurepip`。Debian / Ubuntu 默认 Python 的虚拟环境组件由 `python3-venv` 提供。
- Windows：用 `py -3 --version` 或 `python --version` 查看版本。以下示例使用 `py -3`；若只有 `python` 在 PATH 中，用它替换即可。
- 安装使用 pip，沿用本机的包索引与缓存。离线安装可指定与系统、Python 版本匹配的本地 wheel 目录（`PIP_NO_INDEX=1`、`PIP_FIND_LINKS`）。

| 系统 | 默认虚拟环境（按项目路径区分） | 用户启动命令 |
| --- | --- | --- |
| macOS / Linux | `~/.local/share/LMSC/venvs/<路径哈希>/` | `~/.local/bin/lmsc` |
| Windows | `%LOCALAPPDATA%\LMSC\venvs\<路径哈希>\` | `%LOCALAPPDATA%\LMSC\bin\lmsc.cmd` |

- 在 `WEB-APP/` 查看实际环境路径：`python3 scripts/venv_path.py`；Windows 用 `py -3 .\scripts\venv_path.py`。
- 自定环境：将 `LMSC_VENV_DIR` 设为项目与同步目录之外的绝对路径，首次请指向空目录。安装与启动使用同一设置；移动项目后重新安装。

**手动安装并启动（macOS / Linux，不注册命令）**

```bash
VENV_DIR="$(python3 scripts/venv_path.py)" &&
  python3 -m venv "$VENV_DIR" &&
  "$VENV_DIR/bin/python" -m pip --require-virtualenv install -r requirements.txt &&
  "$VENV_DIR/bin/python" -B run.py
```

**Excel 导入（可选）**：CSV 无需额外依赖。要导入 `.xlsx`，在 `WEB-APP/` 用同一环境安装 `openpyxl`，然后重启服务。

```bash
# macOS / Linux
"$(python3 scripts/venv_path.py)/bin/python" -m pip --require-virtualenv install 'openpyxl>=3.1.0'
```

```powershell
# Windows PowerShell
$venvDir = py -3 .\scripts\venv_path.py
& "$venvDir\Scripts\python.exe" -m pip --require-virtualenv install 'openpyxl>=3.1.0'
```

## 配置

- [run.py](../run.py) 默认仅监听 `127.0.0.1:5050`。`PORT` 可改默认端口；仅需向受信任的局域网开放时使用 `--host 0.0.0.0`。
- [app/config.py](../app/config.py) 读取 `PROJECT_ROOT`、`MODEL_DIR`、`DATA_DIR`、`UPLOADS_DIR`、`RESULTS_DIR`。部分服务按 `PROJECT_ROOT` 定位，单改子目录变量不会迁移全部文件。
- 部署时设置自己的 `SECRET_KEY`。

## 模型与结果

- 导入模型时，只将可信的 `<模型键>.joblib` 和 `<模型键>_feature.joblib` 成对放入 `ml/models/`。保留配套指标与元数据，使用训练时的 scikit-learn 版本。新训练的估计器也保留自己的输入基准与适用范围；单点和批量预测不会因元数据丢失而把原子分数错读为化学式下标。
- 单点、批量预测和成分图选的是具体模型键：`ET` 与 `ET_web` 同时存在时不会互相替代。单点或批量预测未指定模型时才沿用活动模型，或尝试默认 ET。同一次批量请求中重复的化学式只推理一次，返回仍保留输入的顺序、重复行及逐行错误。
- 自定义训练表使用 `formula,Tc`（Tc 单位 K）。称量单只用明确按原子分数训练、覆盖所用元素的模型预测。
- 新训练默认把相同组成留在同一侧：按元素列对原子分数归一、取 12 位小数后分组，种子 42，默认留出约 20% 的**组成**（不是恰好 20% 的行）。选按记录随机时会报告两侧重叠的组成数。指标保存在配套的 `_metrics.json`，划分统计、实际参数和择参结果在 `_metadata.json`；旧文件没有这些信息时不补造。
- 可选自动择参只在训练部分用分组交叉验证比较分裂用的特征数；不接触最终测试温度。模型只在外层训练部分拟合，未用留出记录重新拟合。验证按组成不等于按元素体系、物相、工艺或实验室外推；树间离散范围也不是经校准的置信区间。
- 新模型的 `.joblib` 内附**实际训练过的不同配比**，用于展示候选离训练数据有多远，不含单次实验的实称、原始曲线或备注。分享用自定义数据训练的模型时，也是在分享这些训练配比。旧模型没有训练参考时不拿基础表代替。
- 成分图展示预测 Tc，不是物相稳定性图。高分辨率网格可能占用数 GB 磁盘。

## 更新与迁移

- 在侧栏点「检查更新」。先将页面中的实验记录保存到整批文件并确认下载，备份本地代码改动。更新会覆盖程序文件、删除远端已移除的程序文件；已存盘的上传数据、模型、结果和环境会保留。
- 用启动脚本或 `run.py` 运行的服务更新后会自动重启。若依赖有变，重新运行安装脚本。
- 更新失败时尝试从临时备份恢复。若恢复失败，按报错给出的 `lmsc-recovery-` 路径取回文件。
- 手动迁移：把新版解压到新目录，重新安装，再复制 `data/uploads/`（含索引）、`ml/models/` 和需要的 `results/` 文件。

[浏览器存储与缓存清理](CLEANUP.md) · [跨项目维护清单](../../docs/MAINTENANCE.md)

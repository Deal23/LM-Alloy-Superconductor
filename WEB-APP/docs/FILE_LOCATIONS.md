# 文件与存储位置

项目内路径相对于 `WEB-APP/`；运行时目录按需创建。

## 项目文件

| 路径 | 内容 |
|---|---|
| `run.py`、`app/` | Web 入口、API、服务与界面 |
| `ml/`、`utils/` | 模型、预测、筛选、可视化与数据处理代码 |
| `scripts/`、`tests/` | 安装启动脚本与测试 |
| `requirements.txt` | Python 依赖清单 |
| `data/superconductors.csv` | 默认建模数据，是 LM-based SC 建模表的副本 |
| `utils/atomic_masses.csv` | 配样用的 `periodictable` 2.1.0 冻结原子量表；无标准原子量的元素取代表质量数 |
| `data/uploads/` | 用户上传数据及 `datasets.json` 索引 |
| `ml/models/` | 本地模型、特征、指标及训练元数据 |
| `results/predictions/`、`results/phase/` | 筛选结果及成分图网格数据 |
| `results/logs/` | 轮转应用日志 |
| `logs/`、`results/` | 本地日志及运行结果 |
| `.venv/`、`.venv-windows/` | 旧版项目内环境，不再使用；确认新环境正常后可删除 |

## 运行环境

每个项目路径使用独立的虚拟环境，默认位于项目和同步目录之外：

- macOS / Linux：`~/.local/share/LMSC/venvs/<项目路径哈希>/`；运行 `python3 scripts/venv_path.py` 查看实际位置。
- Windows：`%LOCALAPPDATA%\LMSC\venvs\<项目路径哈希>\`；运行 `python scripts\venv_path.py` 查看实际位置。

可用绝对路径 `LMSC_VENV_DIR` 指向其他非同步目录；安装、启动和注册命令时应使用相同设置。移动项目后重新安装，勿直接移动虚拟环境。Windows 安装脚本还会重新注册指向当前项目的 `lmsc` 启动命令，但不会覆盖其他同名程序。

**手动安装并启动（macOS / Linux）**：在 `WEB-APP/` 目录运行以下命令，无需激活环境。

```bash
VENV_DIR="$(python3 scripts/venv_path.py)"
python3 -m venv "$VENV_DIR"
"$VENV_DIR/bin/python" -m pip install -r requirements.txt
"$VENV_DIR/bin/python" -B run.py
```

**可选 Excel 导入**：CSV 只需基础依赖。导入 `.xlsx` 时，在同一环境中安装 `openpyxl`，然后重启服务。

```bash
# macOS / Linux
"$(python3 scripts/venv_path.py)/bin/python" -m pip install 'openpyxl>=3.1.0'
```

```powershell
# Windows（PowerShell）
$venvDir = python .\scripts\venv_path.py
& "$venvDir\Scripts\python.exe" -m pip install 'openpyxl>=3.1.0'
```

## 配置

`app/config.py` 支持 `PROJECT_ROOT`、`MODEL_DIR`、`DATA_DIR`、`RESULTS_DIR`、`UPLOADS_DIR` 和 `SECRET_KEY`；`run.py` 支持 `PORT`。部分服务仍根据 `PROJECT_ROOT` 推导路径，单独修改目录变量不会迁移全部文件。服务默认只监听 `127.0.0.1`；仅在需要受信任的局域网访问时给启动命令加 `--host 0.0.0.0`。部署时应配置自己的 `SECRET_KEY`。

## 模型与结果

- 使用已有模型：将**可信来源**的 `<模型键>.joblib` 和配套的 `<模型键>_feature.joblib` 放入 `ml/models/`，指标和元数据如有也应一起保留。使用与训练时相同的 scikit-learn 版本。旧模型沿用原输入编码和默认体系限制，称量单不为旧模型推断输入编码。
- 训练任务：模型可在训练前命名，或在「本地模型」页重命名。进度按已完成的树数更新；切换页面不中断任务，刷新页面不自动恢复进度显示，重启服务会中止任务。
- 解读预测：指标取自保存的验证结果，没有 R² 就不计算综合可靠度。评分不是实验成功概率，树间离散范围不是经校准的置信区间。
- 「成分相图」可导出二元、三元及固定其他组分的多元切片（PNG、预测 CSV）。图中是预测 Tc，不代表物相稳定性；高分辨率网格可能耗时很长、占用数 GB 磁盘。

## 更新与迁移

在侧栏检查并确认安装更新。启动脚本或 `run.py` 会在更新后自动重启服务，其他运行方式需手动重启。依赖变化时，重新运行安装脚本。

- **随程序同步**：`app/`、`ml/`（除 `ml/models/`）、`utils/`、`scripts/` 中的程序文件。本地修改会被覆盖，远端不存在的程序文件会被删除。根目录的入口、依赖清单和说明文件，以及内置示例图和示例称量单也会更新。请先备份本地代码改动。
- **保留**：用户数据、模型、结果和环境；浏览器下载的个人称量单不受影响。临时备份放在系统临时目录下以 `lmsc-update-` 开头的子目录中，成功后清除，失败时尝试恢复；若恢复失败，查看报错中的 `lmsc-recovery-` 路径。
- **手动迁移**：无法在线更新时，可将新版 ZIP 解压到新目录，重新安装环境，再迁移 `data/uploads/`（包括索引）、`ml/models/` 和需要的 `results/` 文件，不覆盖新版程序。

## 浏览器与缓存

浏览器管理导出文件的下载位置，并在 localStorage 中保存主题。单点、批量预测和配样勾选在当前页面内使用；称量单保存到浏览器下载位置，不写入模型或训练集。后台任务状态保存在服务进程内存。日志、`__pycache__/` 和 `.pytest_cache/` 可在停止服务后清理；pip 等工具的用户级缓存由各工具管理。详见[清理说明](CLEANUP.md)。

## 开发验证

在 `WEB-APP/` 目录、已安装项目依赖和 `pytest` 的环境中运行 `python -B -m pytest -q -p no:cacheprovider`。如有 Node.js，运行 `node --test tests/*.test.cjs` 检查前端逻辑，无需安装 npm 依赖。发布时同步 `app/__init__.py`、[工作台 README](../README.md) 和 [CITATION.cff](../CITATION.cff) 的 Web 版本号；参见[仓库开发指南](../../CONTRIBUTING.md)。

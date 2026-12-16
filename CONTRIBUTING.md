# 开发规范

## 改动范围

- [`WEB-APP`](WEB-APP/)：本地工作台、安装与启动。终端命令是 `lmsc`。
- [`LM-based-SC`](LM-based-SC/)：在研建模。命令入口是 `python -m lmsc`，与 Web 启动器不同。
- [`JMaterSci_2025_60`](JMaterSci_2025_60/)：已发表研究。保留历史数据、结果和图表来源。

## 提交前

- 一次改动解决一个问题。行为变化补测试，命令变化改对应 README。
- 数据：记录来源、单位、特征顺序和目标列。改冻结表时，同步校验清单与 Web 内置副本。
- 模型：记录环境、数据划分和验证指标。数据或方法改变后重新评估。
- 凭据、个人数据、训练模型、虚拟环境和运行产物不入库。
- 在**改动的项目目录**、对应 Python 环境中验证。Web 后端测试另需 `pytest`；前端测试只需 Node.js。

  | 项目 | 验证命令 |
  | --- | --- |
  | `WEB-APP` | `python -B -m pytest -q`；`node --test` |
  | `LM-based-SC` | `python -m lmsc verify`；`python -m lmsc test -q` |
  | `JMaterSci_2025_60` | `python -m unittest discover -s tests -v` |

## 发布 Web 版本

1. 同步 `WEB-APP/app/__init__.py`、`WEB-APP/README.md`、`WEB-APP/CITATION.cff` 的版本号。
2. 安装或启动有变更时，用临时用户目录验证首次安装、再次启动和同名命令保护。
3. 检查 `git diff --check` 与提交范围；推送后核对 GitHub Actions。

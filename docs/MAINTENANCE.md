# 维护清单

## 怎么验证改动

只改文档：检查链接、图片和章节跳转，运行 `git diff --check`。改程序：在对应项目目录和 Python 环境中运行下表命令。

| 项目 | 验证命令 |
| --- | --- |
| [`WEB-APP`](../WEB-APP/) | `python -B -m pytest -q`（需 `pytest`）；`node --test`（需 Node.js） |
| [`LM-based-SC`](../LM-based-SC/) | `python -m lmsc verify`；`python -m lmsc test -q` |
| [`JMaterSci_2025_60`](../JMaterSci_2025_60/) | `python -m unittest discover -s tests -v` |

`lmsc` 启动 Web 工作台；`python -m lmsc` 是在研项目的研究工具。行为变化补测试，命令变化改对应 README。

如需在本地**不监听端口**地验收 Web，运行 `python -B -m pytest -q --ignore=tests/test_run_cli.py` 和 `node --test`。启动器的端口测试留给 CI；Web 的 Python 和 JavaScript 套件都会在推送及 PR 时运行。

## 数据与模型

- 改冻结表：记录来源、单位、特征顺序和目标列；同步[数据校验清单](../LM-based-SC/data/assets.json)与 [Web 内置副本](../WEB-APP/data/README.md)。
- 改模型或数据：重新评估，记录环境、数据划分和验证指标。保留已发表研究的历史数据、结果和图表来源。
- 凭据、个人数据、训练模型、虚拟环境和运行产物不入库。

## 发布 Web 版本

1. 同步 `WEB-APP/app/__init__.py`、`WEB-APP/README.md`、`WEB-APP/CITATION.cff` 的版本号。
2. 安装或启动有变更时，用临时用户目录验证首次安装、再次启动和同名命令保护。
3. 检查 `git diff --check` 与提交范围；推送后核对 GitHub Actions。

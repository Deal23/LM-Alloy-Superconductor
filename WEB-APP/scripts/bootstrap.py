"""Shared implementation for the install and start scripts; requires only Python's stdlib."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from venv_path import venv_path

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = os.name == "nt"
INSTALL = r".\scripts\install.bat" if WINDOWS else "bash scripts/install.sh"
START = r".\scripts\start.bat" if WINDOWS else "bash scripts/start.sh"


def env_python(directory):
    return directory / ("Scripts/python.exe" if WINDOWS else "bin/python")


def is_venv(directory):
    return (directory / "pyvenv.cfg").is_file() and env_python(directory).is_file()


def launch(directory, args):
    if not is_venv(directory):
        raise ValueError(f"尚未安装可用环境。请在 WEB-APP 目录运行：{INSTALL} --start")
    cmd = [str(env_python(directory)), "-B", str(ROOT / "run.py"), *args]
    if WINDOWS:
        return subprocess.call(cmd, cwd=ROOT)
    os.chdir(ROOT)
    os.execv(cmd[0], cmd)  # Keep the server in the foreground for Ctrl+C.


def install(directory, args):
    if not is_venv(directory):
        # Never create a venv on top of a populated non-venv (e.g. a mistyped override).
        if directory.is_symlink() or (directory.exists() and (not directory.is_dir() or any(directory.iterdir()))):
            raise ValueError(f"目录不是可用的虚拟环境：{directory}。请将 LMSC_VENV_DIR 指向新的空目录。")
        print(f"创建虚拟环境：{directory}", flush=True)
        subprocess.run([sys.executable, "-m", "venv", str(directory)], check=True)
    else:
        print(f"使用已有环境：{directory}", flush=True)

    python = str(env_python(directory))
    probe = "import sys; sys.exit(not (sys.version_info >= (3, 10) and sys.prefix != sys.base_prefix))"
    if subprocess.run([python, "-c", probe]).returncode:
        raise ValueError("需要独立的 Python 3.10+ 虚拟环境。可用 LMSC_VENV_DIR 指定新的空目录。")
    # A venv left by an interrupted install may have an interpreter but no pip.
    has_pip = "import importlib.util, sys; sys.exit(importlib.util.find_spec('pip') is None)"
    if subprocess.run([python, "-c", has_pip]).returncode:
        print("正在为虚拟环境安装 pip（需要 Python 的 ensurepip 组件）。", flush=True)
        subprocess.run([python, "-m", "ensurepip", "--upgrade"], check=True)
    subprocess.run([python, "-m", "pip", "--require-virtualenv", "--disable-pip-version-check", "install",
                    "-r", str(ROOT / "requirements.txt")], cwd=ROOT, check=True)
    if not args.no_shortcut:
        result = subprocess.run([python, "-B", str(ROOT / "scripts" / "register_lmsc.py")], cwd=ROOT)
        if result.returncode:
            print("未注册快捷命令；仍可使用项目内的启动脚本。", file=sys.stderr)
    if args.start is not None:
        return launch(directory, args.start)
    print(f"安装完成。也可在 WEB-APP 目录运行：{START}")
    return 0


def main(argv):
    if sys.version_info < (3, 10):
        print("需要 Python 3.10 或更新版本，推荐 Python 3.12。", file=sys.stderr)
        return 1
    if not argv or argv[0] not in ("install", "start"):
        print("用法：bootstrap.py {install|start} [参数]", file=sys.stderr)
        return 2
    try:
        if argv[0] == "start":
            return launch(venv_path(), argv[1:])  # No pip or installation during normal startup.
        parser = argparse.ArgumentParser(prog=INSTALL, description="安装 LMSC 本地 Web 工作台")
        parser.add_argument("--no-shortcut", action="store_true", help="只安装依赖，不注册 lmsc 命令")
        parser.add_argument("--start", nargs=argparse.REMAINDER, metavar="启动参数",
                            help="安装后立即启动；后续参数传给工作台（如 --port 8080、--no-browser）")
        args = parser.parse_args(argv[1:])
        return install(venv_path(), args)
    except subprocess.CalledProcessError as exc:
        print(f"安装未完成（退出码 {exc.returncode}）。请查看上方的安装错误后重试。", file=sys.stderr)
        return 1
    except (ValueError, OSError) as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

#!/bin/sh
set -eu
command -v python3 >/dev/null 2>&1 || { echo '找不到 python3。请使用已注册的 lmsc 命令，或安装 Python 3.10+。' >&2; exit 1; }
exec python3 -B "$(dirname "$0")/bootstrap.py" start "$@"

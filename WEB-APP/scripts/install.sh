#!/bin/sh
set -eu
command -v python3 >/dev/null 2>&1 || { echo '请先安装 Python 3.10+（推荐 3.12）。' >&2; exit 1; }
exec python3 -B "$(dirname "$0")/bootstrap.py" install "$@"

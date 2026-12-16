@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "PYTHONUTF8=1"
rem Prefer the Windows Python launcher; a python.exe on PATH works too.
py -3 -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if not errorlevel 1 goto with_py
python -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if not errorlevel 1 goto with_python
echo Python 3.10+ is required. Install Python 3.12 with the launcher or add it to PATH. 1>&2
exit /b 1
:with_py
py -3 -B "%~dp0bootstrap.py" %*
exit /b %errorlevel%
:with_python
python -B "%~dp0bootstrap.py" %*
exit /b %errorlevel%

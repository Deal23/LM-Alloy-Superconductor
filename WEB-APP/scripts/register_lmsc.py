"""Register a per-user lmsc launcher without replacing other commands."""

import ntpath
import os
from pathlib import Path
import shlex
import shutil
import stat
import sys
import tempfile

WINDOWS = os.name == "nt"
if WINDOWS:
    import ctypes
    import winreg


def _windows_stub(python, entry):
    def quoted(path):
        return '"' + str(path).replace("%", "%%") + '"'

    command = f"{quoted(python)} -B {quoted(entry)} %*"
    lines = ["@echo off", "rem LMSC web app launcher", "setlocal EnableExtensions DisableDelayedExpansion"]
    if command.isascii():
        lines.append(command)
    else:
        # cmd reads batch files in the console code page. Switch before the
        # first UTF-8 path, then restore the caller's code page and exit status.
        chcp = r'"%SystemRoot%\System32\chcp.com"'
        lines.extend([
            'set "_lmsc_cp="',
            f'for /f "tokens=2 delims=:" %%C in (\'{chcp}\') do set "_lmsc_cp=%%C"',
            f"{chcp} 65001 >nul", command, 'set "_lmsc_rc=%errorlevel%"',
            f"if defined _lmsc_cp {chcp} %_lmsc_cp% >nul", "exit /b %_lmsc_rc%",
        ])
    return ("\r\n".join(lines) + "\r\n").encode("utf-8")


def _create(path, content):
    with path.open("xb") as stream:  # Never clobber a file that just appeared.
        if not WINDOWS:
            os.fchmod(stream.fileno(), 0o700)
        stream.write(content)


def _install(launcher, content):
    existing = shutil.which("lmsc")
    if existing and Path(existing).resolve() != launcher.resolve():
        raise ValueError(f"lmsc already exists at {existing}")

    launcher.parent.mkdir(parents=True, exist_ok=True)
    try:
        info = launcher.lstat()  # Do not follow even a dangling symlink.
    except FileNotFoundError:
        _create(launcher, content)
        return
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"refusing to replace symlink or non-regular file: {launcher}")
    with launcher.open("rb") as stream:
        old = stream.read(len(content) + 1)
    # Match the complete, generated two-line header, including legacy .cmd
    # files in the Windows ANSI code page. Never decode an unknown file.
    if old.splitlines()[:2] != content.splitlines()[:2]:
        raise ValueError(f"{launcher} is not managed by LMSC")
    if old == content and (WINDOWS or info.st_mode & stat.S_IXUSR):
        return
    # Replace the managed file, not the contents of a possibly shared inode.
    with tempfile.TemporaryDirectory(dir=launcher.parent) as directory:
        staged = Path(directory) / launcher.name
        _create(staged, content)
        if not os.path.samestat(info, launcher.lstat()):
            raise ValueError(f"{launcher} changed during registration")
        staged.replace(launcher)


def _add_windows_path(directory):
    def normalized(value):
        return ntpath.normcase(ntpath.normpath(value))

    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0,
                        winreg.KEY_READ | winreg.KEY_SET_VALUE) as key:
        try:
            path, kind = winreg.QueryValueEx(key, "Path")
        except FileNotFoundError:
            path, kind = "", winreg.REG_EXPAND_SZ
        if not isinstance(path, str) or kind not in (winreg.REG_SZ, winreg.REG_EXPAND_SZ):
            raise ValueError("HKCU Environment\\Path is not a string value")
        entries = (entry.strip().strip('"') for entry in path.split(";") if entry.strip())
        addition = str(directory)
        if kind == winreg.REG_EXPAND_SZ:
            entries = map(winreg.ExpandEnvironmentStrings, entries)
            if "%" in addition:  # A literal %VAR% in a username must not expand.
                addition = r"%LOCALAPPDATA%\LMSC\bin"
        if any(normalized(entry) == normalized(directory) for entry in entries):
            return
        separator = ";" if path and not path.endswith(";") else ""
        winreg.SetValueEx(key, "Path", 0, kind, path + separator + addition)
        ctypes.windll.user32.SendMessageTimeoutW(0xFFFF, 0x001A, 0, "Environment", 2, 5000, None)


def main():
    try:
        # Do not resolve the interpreter symlink: it selects the installed venv.
        python = Path(sys.executable or "").absolute()
        entry = Path(__file__).resolve().parents[1] / "run.py"
        if not python.is_file() or not os.access(python, os.X_OK):
            raise ValueError(f"not an executable Python interpreter: {python}")
        if not entry.is_file() or not os.access(entry, os.R_OK):
            raise ValueError(f"missing or unreadable entry point: {entry}")

        if WINDOWS:
            base = Path(os.environ.get("LOCALAPPDATA", ""))
            if not base.is_absolute() or ";" in str(base):
                raise ValueError("LOCALAPPDATA is missing or not a usable absolute PATH entry")
            launcher = base / "LMSC" / "bin" / "lmsc.cmd"
            _install(launcher, _windows_stub(python, entry))
            _add_windows_path(launcher.parent)
            print(f'Registered lmsc: "{launcher}". Open a new terminal to use it.')
        else:
            home = Path.home()
            if os.environ.get("HOME") == "" or not home.is_absolute():
                raise ValueError("HOME is empty or not an absolute path")
            launcher = home / ".local" / "bin" / "lmsc"
            command = f'exec {shlex.quote(str(python))} -B {shlex.quote(str(entry))} "$@"'
            _install(launcher, os.fsencode(f"#!/bin/sh\n# Managed by LMSC scripts/register_lmsc.py\n{command}\n"))
            if not os.access(launcher, os.X_OK):
                raise PermissionError(f"launcher is not executable: {launcher}")
            print(f"Registered lmsc: {shlex.quote(str(launcher))}")
            if os.path.realpath(launcher.parent) not in map(os.path.realpath, os.get_exec_path()):
                print('~/.local/bin is not on PATH. To use lmsc in this terminal, run:\n'
                      '  export PATH="$HOME/.local/bin:$PATH"\n'
                      'Optionally add that export to your shell profile for future terminals.')
    except (OSError, ValueError, RuntimeError) as exc:
        fallback = r"scripts\start.bat" if WINDOWS else "scripts/start.sh"
        print(f"lmsc registration skipped: {exc}. Use {fallback} instead.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")  # e.g. a redirected Windows console
    sys.exit(main())

"""Per-user registration tests. Never use the real home or Windows registry."""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
import importlib.util
import io
import json
import ntpath
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "register_lmsc.py"
spec = importlib.util.spec_from_file_location("register_lmsc", SCRIPT)
register = importlib.util.module_from_spec(spec)
spec.loader.exec_module(register)


class Sandbox(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.enter = stack.enter_context
        self.root = Path(self.enter(tempfile.TemporaryDirectory())).resolve()
        self.home = self.root / "用户's home"
        self.other_bin = self.root / "other bin"
        self.local = self.root / "Local AppData"
        self.home.mkdir()
        self.other_bin.mkdir()
        self.enter(mock.patch.dict(os.environ, {
            "HOME": str(self.home), "USERPROFILE": str(self.home),
            "LOCALAPPDATA": str(self.local), "PATH": str(self.other_bin),
        }))

    def call_main(self, expected_status):
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            status = register.main()
        self.assertEqual(status, expected_status, output.getvalue())
        return output.getvalue()


@unittest.skipUnless(os.name == "posix", "POSIX shell launcher")
class PosixRegistrationTests(Sandbox):
    def setUp(self):
        super().setUp()
        self.launcher = self.home / ".local" / "bin" / "lmsc"

    def test_real_venv_from_another_cwd_and_repeat(self):
        project = self.root / "项目 user's $checkout"
        (project / "scripts").mkdir(parents=True)
        script = Path(shutil.copy(SCRIPT, project / "scripts"))
        entry = project / "run.py"
        entry.write_text("import json, os, sys\n"
                         "print(json.dumps([sys.executable, sys.prefix, sys.dont_write_bytecode, "
                         "os.getcwd(), sys.argv]))\nsys.exit(23)\n", encoding="utf-8")
        profile = self.home / ".profile"
        profile.write_bytes(b"# my settings\n")
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        for key in ("PYTHONDONTWRITEBYTECODE", "PYTHONHOME", "PYTHONPATH", "__PYVENV_LAUNCHER__"):
            env.pop(key, None)

        def run(*args):
            return subprocess.run(args, cwd=self.other_bin, env=env, capture_output=True,
                                  encoding="utf-8", timeout=30)

        venv = self.root / "环境 'quoted' $venv"
        result = run(sys.executable, "-B", "-m", "venv", "--without-pip", venv)
        self.assertEqual(result.returncode, 0, result.stderr)
        python = venv / "bin" / "python"
        result = run(python, "-B", script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(shlex.quote(str(self.launcher)), result.stdout)
        self.assertIn('export PATH="$HOME/.local/bin:$PATH"', result.stdout)
        self.assertIn("shell profile", result.stdout)
        self.assertTrue(os.access(self.launcher, os.X_OK))
        args = ["--host", "two words", "", "O'Reilly $HOME *", "中文"]
        result = run(self.launcher, *args)
        self.assertEqual(result.returncode, 23, result.stderr)
        self.assertEqual(json.loads(result.stdout), [str(python), str(venv), True,
                                                     str(self.other_bin), [str(entry), *args]])

        os.utime(self.launcher, (1_000_000_000, 1_000_000_000))
        before = self.launcher.stat()
        env["PATH"] = str(self.launcher.parent) + os.pathsep + env["PATH"]
        result = run(python, "-B", script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("export PATH=", result.stdout)
        self.assertEqual(self.launcher.stat().st_mtime_ns, before.st_mtime_ns)
        self.assertEqual(run("lmsc", *args).returncode, 23)
        self.assertEqual(profile.read_bytes(), b"# my settings\n")
        self.assertEqual(set(self.home.iterdir()), {profile, self.home / ".local"})

    def test_conflicting_command_on_path(self):
        other = self.other_bin / "lmsc"
        other.write_bytes(b"#!/bin/sh\nexit 7\n")
        other.chmod(0o700)
        message = self.call_main(1)
        self.assertIn(str(other), message)
        self.assertIn("scripts/start.sh", message)
        self.assertFalse(self.launcher.exists())
        self.assertEqual(other.read_bytes(), b"#!/bin/sh\nexit 7\n")

    def test_unowned_and_unreadable_destination(self):
        self.launcher.parent.mkdir(parents=True)
        custom = b"#!/bin/sh\n# LMSC web app launcher\n# Managed by LMSC scripts/register_lmsc.py\n\xff"
        self.launcher.write_bytes(custom)
        self.assertIn("not managed", self.call_main(1))
        with mock.patch.object(Path, "open", side_effect=PermissionError("unreadable")):
            self.assertIn("unreadable", self.call_main(1))
        self.assertEqual(self.launcher.read_bytes(), custom)

    def test_live_and_broken_symlinks_are_never_claimed(self):
        self.launcher.parent.mkdir(parents=True)
        target = self.root / "unrelated file"
        content = b"#!/bin/sh\n# Managed by LMSC scripts/register_lmsc.py\nexit 9\n"
        target.write_bytes(content)
        self.launcher.symlink_to(target)
        self.call_main(1)
        self.assertEqual(self.launcher.readlink(), target)
        self.assertEqual(target.read_bytes(), content)
        target.unlink()
        self.call_main(1)
        self.assertEqual(self.launcher.readlink(), target)
        self.assertFalse(target.exists())

    def test_refreshes_stale_managed_file_without_modifying_other_links(self):
        self.call_main(0)
        expected = self.launcher.read_bytes()
        stale = b"\n".join(expected.splitlines()[:2]) + b"\nexit 8\n"
        self.launcher.write_bytes(stale)
        self.launcher.chmod(0o600)
        shared = self.root / "other name"
        os.link(self.launcher, shared)
        self.call_main(0)
        self.assertEqual(self.launcher.read_bytes(), expected)
        self.assertTrue(os.access(self.launcher, os.X_OK))
        self.assertEqual(shared.read_bytes(), stale)

    def test_invalid_targets(self):
        with mock.patch.object(register, "__file__", str(self.root / "scripts" / SCRIPT.name)):
            self.assertIn("entry point", self.call_main(1))
        self.assertFalse(self.launcher.exists())
        self.launcher.mkdir(parents=True)
        self.call_main(1)
        self.assertTrue(self.launcher.is_dir())


class WindowsRegistrationTests(Sandbox):
    def setUp(self):
        super().setUp()
        self.enter(mock.patch.object(register, "WINDOWS", True))
        self.registry = mock.MagicMock(REG_SZ=1, REG_EXPAND_SZ=2, KEY_READ=0x20019, KEY_SET_VALUE=2)
        self.registry.ExpandEnvironmentStrings.side_effect = ntpath.expandvars
        self.enter(mock.patch.object(register, "winreg", self.registry, create=True))
        ctypes = self.enter(mock.patch.object(register, "ctypes", create=True))
        self.broadcast = ctypes.windll.user32.SendMessageTimeoutW
        self.launcher = self.local / "LMSC" / "bin" / "lmsc.cmd"

    def test_legacy_marker_quoted_windows_paths_and_repeat(self):
        project = self.root / "研究 %PATH% ! app"
        project.mkdir()
        entry = project / "run.py"
        entry.write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
        self.enter(mock.patch.object(register, "__file__", str(project / "scripts" / SCRIPT.name)))
        self.launcher.parent.mkdir(parents=True)
        self.launcher.write_bytes(b'@echo off\r\nrem LMSC web app launcher\r\n"C:\\old-\x82" %*\r\n')
        original = r'C:\other bin;"%SystemRoot%\test";'
        kind = self.registry.REG_EXPAND_SZ
        self.registry.QueryValueEx.return_value = (original, kind)
        self.call_main(0)
        self.registry.OpenKey.assert_called_once_with(self.registry.HKEY_CURRENT_USER, "Environment", 0,
                                                      self.registry.KEY_READ | self.registry.KEY_SET_VALUE)
        key = self.registry.OpenKey.return_value.__enter__.return_value
        self.registry.SetValueEx.assert_called_once_with(key, "Path", 0, kind, original + str(self.launcher.parent))
        self.broadcast.assert_called_once()
        content = self.launcher.read_bytes().decode("utf-8")
        self.assertTrue(content.startswith("@echo off\r\nrem LMSC web app launcher\r\n"))
        self.assertIn("DisableDelayedExpansion", content)
        self.assertIn("65001", content)
        self.assertIn(f'"{sys.executable.replace("%", "%%")}" -B "{str(entry).replace("%", "%%")}" %*', content)

        self.registry.QueryValueEx.return_value = (original + r'"%LOCALAPPDATA%\lmsc\BIN\"', kind)
        os.utime(self.launcher, (1_000_000_000, 1_000_000_000))
        before = self.launcher.stat()
        self.call_main(0)
        self.assertEqual(self.launcher.stat().st_mtime_ns, before.st_mtime_ns)
        self.assertEqual(self.registry.SetValueEx.call_count, 1)
        self.assertEqual(self.broadcast.call_count, 1)

        if os.name == "nt":  # Execute only the sandbox .cmd, never a registry-writing subprocess.
            result = subprocess.run([os.environ["COMSPEC"], "/d", "/c", "lmsc.cmd", "two words", "!"],
                                    cwd=self.other_bin, env=dict(os.environ, PATH=str(self.launcher.parent)),
                                    capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), ["two words", "!"])

    def test_missing_path_value_and_literal_registry_strings(self):
        local = self.root / "Local %PATH% Data"
        self.enter(mock.patch.dict(os.environ, {"LOCALAPPDATA": str(local)}))
        self.registry.QueryValueEx.side_effect = FileNotFoundError
        self.call_main(0)
        variable = r"%LOCALAPPDATA%\LMSC\bin"
        self.assertEqual(self.registry.SetValueEx.call_args.args[-2:], (self.registry.REG_EXPAND_SZ, variable))

        # Unlike REG_EXPAND_SZ, a percent sign in REG_SZ is literal.
        self.registry.QueryValueEx.side_effect = None
        self.registry.QueryValueEx.return_value = (variable, self.registry.REG_SZ)
        self.call_main(0)
        self.assertEqual(self.registry.SetValueEx.call_args.args[-2:],
                         (self.registry.REG_SZ, variable + ";" + str(local / "LMSC" / "bin")))

    def test_conflict_or_unavailable_registry(self):
        other = self.other_bin / "lmsc.exe"
        with mock.patch.object(register.shutil, "which", return_value=str(other)):
            self.assertIn(str(other), self.call_main(1))
        self.registry.OpenKey.assert_not_called()
        self.assertFalse(self.launcher.exists())
        self.registry.OpenKey.side_effect = PermissionError("registry unavailable")
        message = self.call_main(1)
        self.assertIn("registry unavailable", message)
        self.assertIn(r"scripts\start.bat", message)
        self.registry.SetValueEx.assert_not_called()


if __name__ == "__main__":
    unittest.main()

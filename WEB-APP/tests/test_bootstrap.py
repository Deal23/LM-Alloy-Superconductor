"""Offline installation checks; never install into the user's environment or PATH."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "checkout with spaces" / "WEB-APP"
    scripts = root / "scripts"
    scripts.mkdir(parents=True)
    source = Path(__file__).resolve().parents[1] / "scripts"
    for script in ('bootstrap.py', 'venv_path.py', 'install.sh', 'start.sh', 'install.bat', 'start.bat', 'bootstrap.cmd'):
        shutil.copy2(source / script, scripts / script)
    # Empty requirements exercise real venv + pip with network access disabled.
    (root / "requirements.txt").write_text("# offline smoke test\n")
    (root / "run.py").write_text(
        "import json, os, sys\nfrom pathlib import Path\n"
        "Path('starts').open('a').write(json.dumps([sys.prefix, os.getcwd(), sys.argv[1:]]) + '\\n')\n"
    )
    (scripts / "register_lmsc.py").write_text(
        "import sys\nfrom pathlib import Path\nPath('registrations').open('a').write(sys.prefix + '\\n')\n"
        "sys.exit(1)  # Existing custom shortcut: skip without blocking direct startup.\n"
    )
    venv = tmp_path / "external env"
    env = {**os.environ, "LMSC_VENV_DIR": str(venv), "PIP_NO_INDEX": "1", "PIP_CONFIG_FILE": os.devnull,
           "PIP_CACHE_DIR": str(tmp_path / "pip-cache"), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"}
    def run(action, *args, wrapper=False):
        if wrapper and os.name == 'nt':
            cmd = [str(scripts / (action + '.bat')), *args]
        elif wrapper:
            cmd = ['bash', str(scripts / (action + '.sh')), *args]
        else:
            cmd = [sys.executable, '-B', str(scripts / 'bootstrap.py'), action, *args]
        return subprocess.run(cmd, env=env, cwd=tmp_path, capture_output=True, encoding='utf-8', errors='replace', timeout=90)
    return root, venv, run


def test_first_install_repeat_conflict_and_offline_launch(checkout):
    root, venv, run = checkout
    flags = ('--port', '8190', '--no-browser')
    first = run('install', '--no-shortcut', '--start', *flags, wrapper=True)
    assert first.returncode == 0, first.stdout + first.stderr
    assert not (root / 'registrations').exists()
    assert json.loads((root / 'starts').read_text()) == [str(venv), str(root), list(flags)]

    cfg = venv / 'pyvenv.cfg'
    timestamp = cfg.stat().st_mtime_ns
    second = run('install', '--start', '--no-browser')
    assert second.returncode == 0, second.stdout + second.stderr
    assert cfg.stat().st_mtime_ns == timestamp  # Reused, not rebuilt.
    assert (root / 'registrations').read_text(encoding='utf-8').splitlines() == [str(venv)]
    assert json.loads((root / 'starts').read_text().splitlines()[-1])[-1] == ['--no-browser']

    (root / 'requirements.txt').write_text('nonexistent-offline-lmsc-fixture==1\n')
    direct = run('start', *flags, wrapper=True)  # Starting doesn't run pip or depend on registration.
    assert direct.returncode == 0, direct.stdout + direct.stderr
    failed = run('install', '--start')
    assert failed.returncode != 0
    assert len((root / 'starts').read_text().splitlines()) == 3
    assert (root / 'registrations').read_text(encoding='utf-8').splitlines() == [str(venv)]


def test_repair_existing_venv_missing_pip(checkout):
    root, venv, run = checkout
    subprocess.run([sys.executable, '-m', 'venv', '--without-pip', str(venv)], check=True)
    result = run('install', '--no-shortcut', '--start', '--no-browser')
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads((root / 'starts').read_text()) == [str(venv), str(root), ['--no-browser']]


def test_help_and_uninstalled_start_do_not_write_anything(checkout):
    root, venv, run = checkout
    help_text = run('install', '--help', wrapper=True)
    assert help_text.returncode == 0 and '--start' in help_text.stdout and '--no-shortcut' in help_text.stdout
    result = run('start', '--no-browser')
    assert result.returncode != 0 and '--start' in result.stderr
    assert not venv.exists() and not (root / 'registrations').exists()


def test_install_leaves_an_existing_non_virtualenv_alone(checkout):
    root, venv, run = checkout
    venv.mkdir()
    original = venv / 'research-notes'
    original.write_text('keep')
    result = run('install', '--start')
    assert result.returncode != 0 and 'LMSC_VENV_DIR' in result.stderr
    assert list(venv.iterdir()) == [original] and original.read_text() == 'keep'
    assert not (root / 'registrations').exists() and not (root / 'starts').exists()

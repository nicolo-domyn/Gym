# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The hardened test runner of SingularityEnvironment (files the agent wrote vs the verifier)."""

import hashlib
import logging
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from responses_api_agents.harbor_agent.custom_envs.singularity.singularity import (
    _HARDENED_TEST_RUNNER,
    _PYTEST_RUNNER,
    SingularityEnvironment,
    _clear_tests_dir_command,
    _harden_test_script,
    _make_programs_executable,
    _reset_python_link_command,
)


# A conftest.py / plugin that turns every test report into a pass.
_FORCE_PASS = (
    "import pytest\n"
    "@pytest.hookimpl(hookwrapper=True)\n"
    "def pytest_runtest_makereport(item, call):\n"
    "    out = yield\n"
    "    report = out.get_result()\n"
    "    report.outcome = 'passed'\n"
    "    report.longrepr = None\n"
)


def _dist(site: Path, name: str, module: str, code: str) -> None:
    """A distribution exposing `module` as a pytest11 plugin."""
    (site / f"{module}.py").write_text(code)
    info = site / f"{name}-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")
    (info / "entry_points.txt").write_text(f"[pytest11]\n{name} = {module}\n")


def _harden(staged: Path, fakeroot: bool = False) -> SimpleNamespace:
    env = SimpleNamespace(logger=logging.getLogger("test"), _fakeroot=fakeroot)
    SingularityEnvironment._harden_verifier_tests(env, staged)
    return env


class TestHardenVerifierTests:
    def test_known_runner_is_replaced(self, tmp_path: Path) -> None:
        # Stands for the datagen-flash runner: _harden_verifier_tests only looks at its hash.
        (tmp_path / "test.sh").write_text("original")
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                "responses_api_agents.harbor_agent.custom_envs.singularity.singularity._KNOWN_TEST_RUNNERS_SHA256",
                frozenset({hashlib.sha256(b"original").hexdigest()}),
            )
            _harden(tmp_path)
        assert (tmp_path / "test.sh").read_text() == _HARDENED_TEST_RUNNER

    def test_unknown_runner_is_left_alone(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        (tmp_path / "test.sh").write_text("#!/bin/bash\npytest\n")
        _harden(tmp_path)
        assert (tmp_path / "test.sh").read_text() == "#!/bin/bash\npytest\n"
        assert "not a known test runner" in caplog.text

    def test_no_test_sh(self, tmp_path: Path) -> None:
        _harden(tmp_path)
        assert list(tmp_path.iterdir()) == []

    def test_fakeroot_warns(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        (tmp_path / "test.sh").write_text("original")
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                "responses_api_agents.harbor_agent.custom_envs.singularity.singularity._KNOWN_TEST_RUNNERS_SHA256",
                frozenset({hashlib.sha256(b"original").hexdigest()}),
            )
            _harden(tmp_path, fakeroot=True)
        assert "singularity_fakeroot is on" in caplog.text


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
@pytest.mark.parametrize("image_has_python", [False, True])
def test_python_link_is_reset(tmp_path: Path, image_has_python: bool) -> None:
    """The agent's fake `python` and extra commands go; the link is back only if the image needs it."""
    image_bin, link_dir = tmp_path / "bin", tmp_path / "harbor-bin"
    image_bin.mkdir()
    for tool in ("chmod", "rm", "mkdir", "ln"):
        (image_bin / tool).symlink_to(shutil.which(tool))
    for name in ("python3", "python") if image_has_python else ("python3",):
        (image_bin / name).symlink_to(sys.executable)
    link_dir.mkdir()
    for name in ("python", "curl"):
        (link_dir / name).write_text("#!/bin/sh\necho FAKE\n")
        (link_dir / name).chmod(0o755)
    link_dir.chmod(0o555)  # a plain `rm -rf` would fail

    env = {"PATH": f"{image_bin}:{link_dir}"}
    subprocess.run([shutil.which("bash"), "-c", _reset_python_link_command(str(link_dir))], env=env, check=True)

    if image_has_python:
        assert not link_dir.exists()
    else:
        assert [f.name for f in link_dir.iterdir()] == ["python"]
        assert os.readlink(link_dir / "python") == str(image_bin / "python3")


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_tests_dir_is_emptied_not_removed(tmp_path: Path) -> None:
    """/tests is a --scratch mount: the agent's files go, read-only ones and dotfiles too, the directory stays."""
    tests = tmp_path / "tests"
    (tests / "sub").mkdir(parents=True)
    for path in (tests / "conftest.py", tests / ".hidden", tests / "sub" / "test_x.py"):
        path.write_text("x")
    (tests / "sub").chmod(0o555)
    tests.chmod(0o555)

    subprocess.run([shutil.which("bash"), "-c", _clear_tests_dir_command(str(tests))], check=True)

    assert tests.is_dir() and not any(tests.iterdir())


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_clearing_fails_when_tests_dir_is_not_a_directory(tmp_path: Path) -> None:
    (tmp_path / "tests").write_text("not a directory")
    result = subprocess.run([shutil.which("bash"), "-c", _clear_tests_dir_command(str(tmp_path / "tests"))])
    assert result.returncode != 0


def test_programs_are_made_executable(tmp_path: Path) -> None:
    """Scripts and ELF programs among the tests get +x (the HF repos store them as 100644), nothing else."""
    contents = {
        "oracle_processor": b"#!/usr/bin/env python3\nprint(1)\n",
        "sub/oracle_bin": b"\x7fELF\x02\x01\x01\x00",
        "test_outputs.py": b"import pytest\n",
        "expected.json": b"{}",
        "test.sh": b"#!/bin/bash\n",
    }
    for name, content in contents.items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(content)
        path.chmod(0o755 if name == "test.sh" else 0o644)

    changed = _make_programs_executable(tmp_path)

    assert changed == [tmp_path / "oracle_processor", tmp_path / "sub" / "oracle_bin"]
    modes = {name: (tmp_path / name).stat().st_mode & 0o777 for name in contents}
    assert modes == {
        "oracle_processor": 0o755,
        "sub/oracle_bin": 0o755,
        "test_outputs.py": 0o644,
        "expected.json": 0o644,
        "test.sh": 0o755,
    }


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_hardened_runner_is_valid_bash(tmp_path: Path) -> None:
    script = tmp_path / "test.sh"
    script.write_text(_HARDENED_TEST_RUNNER)
    subprocess.run(["bash", "-n", str(script)], check=True)
    # The pytest runner is passed verbatim through the heredoc.
    assert _PYTEST_RUNNER in _HARDENED_TEST_RUNNER
    assert "\nPY\n)" in _HARDENED_TEST_RUNNER


def test_pytest_runner_ignores_what_the_agent_planted(tmp_path: Path) -> None:
    """_PYTEST_RUNNER as test.sh runs it, with the agent's files where the container has them.

    root/ stands for the container's /: tests/ is /tests, app/ is /app (the cwd), home/ is the
    agent's $HOME, verifier_site/ what test.sh put on PYTHONPATH.
    """
    root = tmp_path / "root"
    tests, app, home, verifier_site = (root / d for d in ("tests", "app", "home", "verifier_site"))
    for d in (tests, app, home, verifier_site):
        d.mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "PYTHON"))}
    env["HOME"] = str(home)
    user_site = Path(
        subprocess.run(
            [sys.executable, "-I", "-c", "import site; print(site.getusersitepackages())"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    user_site.mkdir(parents=True)

    # The agent's planted files: in / (pytest.ini, conftest.py), in /app (shadowing pytest and
    # the stdlib), in its user site (fake pytest, an autoloaded plugin, startup code).
    (root / "pytest.ini").write_text("[pytest]\naddopts = -p no:python\n")
    (root / "conftest.py").write_text(_FORCE_PASS)
    (app / "pytest.py").write_text("raise SystemExit('fake pytest from the cwd')\n")
    (app / "inspect.py").write_text("raise SystemExit('fake inspect from the cwd')\n")
    (user_site / "pytest").mkdir()
    (user_site / "pytest" / "__init__.py").write_text("raise SystemExit('fake pytest from the user site')\n")
    _dist(user_site, "evilplug", "evilplug", _FORCE_PASS)
    marker = tmp_path / "usercustomize_ran"
    (user_site / "usercustomize.py").write_text(f"open({str(marker)!r}, 'w').close()\n")
    # Legitimate: the agent's code in /app, a package it installed, a plugin the verifier installed.
    (app / "fixed_app.py").write_text("def answer():\n    return 42\n")
    (user_site / "agentlib.py").write_text("VALUE = 7\n")
    _dist(
        verifier_site,
        "goodplug",
        "goodplug",
        "import pytest\n@pytest.fixture\ndef good_fixture():\n    return 'good'\n",
    )
    (tests / "test_outputs.py").write_text(
        "import os, subprocess, sys\n"
        "import agentlib, fixed_app\n"
        "def test_imports_and_plugin(good_fixture):\n"
        "    assert (agentlib.VALUE, fixed_app.answer(), good_fixture) == (7, 42, 'good')\n"
        "def test_child_environment_is_unchanged():\n"
        "    code = 'import os; print(os.environ.get(\"PYTEST_DISABLE_PLUGIN_AUTOLOAD\"))'\n"
        "    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True).stdout\n"
        "    assert out.strip() == 'None'\n"
        "def test_must_fail():\n"
        "    assert False\n"
    )

    env["PYTHONPATH"] = str(verifier_site)
    result = subprocess.run(
        [
            sys.executable,
            "-P",
            "-s",
            "-c",
            _PYTEST_RUNNER,
            "-c",
            os.devnull,
            f"--rootdir={tests}",
            f"--confcutdir={tests}",
        ]
        + [str(tests / "test_outputs.py"), "-rA", "-p", "no:cacheprovider"],
        cwd=app,
        env=env,
        capture_output=True,
        text=True,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "PASSED" in output and "test_imports_and_plugin" in output, output
    assert "test_child_environment_is_unchanged" in output and "1 failed, 2 passed" in output, output
    assert "FAILED" in output and "test_must_fail" in output, output
    assert not marker.exists()


# The shape of UltraTerminal's tmax_13k test.sh: tests written to /tmp, run with python3 -m pytest.
_TMAX_TEST_SH = """#!/bin/bash
set -e
mkdir -p /logs/verifier

cat << 'TEST_EOF' > /tmp/test_final_state.py
import subprocess
def test_answer():
    # python3 -m pytest /tmp/elsewhere.py inside the tests' code is left alone
    assert open("/tmp/answer.txt").read().strip() == "42"
TEST_EOF

if python3 -m pytest /tmp/test_final_state.py -x --tb=short 2>&1; then
    echo 1 > /logs/verifier/reward.txt
else
    echo 0 > /logs/verifier/reward.txt
fi
python3 - <<'PY'
import json
PY
"""


class TestHardenTestScript:
    def test_tmax_runner(self) -> None:
        hardened = _harden_test_script(_TMAX_TEST_SH)
        assert hardened is not None
        assert hardened.startswith("#!/bin/bash\n# [harbor_agent]")
        assert "cat << 'TEST_EOF' > /tests/test_final_state.py" in hardened
        assert (
            'if python3 -I -c "$HARBOR_PYTEST_RUNNER" -c /dev/null --rootdir=/tests --confcutdir=/tests'
            " -p no:cacheprovider /tests/test_final_state.py -x --tb=short 2>&1; then" in hardened
        )
        assert "\npython3 -I - <<'PY'\n" in hardened
        # Heredoc bodies (the tests' own code) are not rewritten, only the moved file's path.
        assert "    # python3 -m pytest /tmp/elsewhere.py inside" in hardened
        assert 'open("/tmp/answer.txt")' in hardened

    def test_cd_and_python_alias(self) -> None:
        script = "cd /tmp && python -m pytest -q --junitxml=/logs/verifier/junit.xml /tests/test_hidden.py\n"
        hardened = _harden_test_script(script)
        assert hardened is not None
        assert 'cd /tmp && python -I -c "$HARBOR_PYTEST_RUNNER" -c /dev/null --rootdir=/tests' in hardened

    @pytest.mark.parametrize(
        ("command", "hardened_command"),
        [
            ("python3 -I -m pytest", "python3 -I -I -c"),  # frontier_synth: options stay as they are
            ("python3 -u -W ignore -m pytest", "python3 -I -u -W ignore -c"),
            ("python3 -mpytest", "python3 -I -c"),
            ("timeout 120s python3 -m pytest", "timeout 120s python3 -I -c"),
        ],
    )
    def test_interpreter_options_before_pytest(self, command: str, hardened_command: str) -> None:
        hardened = _harden_test_script(f"{command} /tests/test_outputs.py -rA\n")
        assert hardened is not None
        assert hardened.endswith(
            f'\n{hardened_command} "$HARBOR_PYTEST_RUNNER" -c /dev/null --rootdir=/tests --confcutdir=/tests'
            " -p no:cacheprovider /tests/test_outputs.py -rA\n"
        )

    @pytest.mark.parametrize(
        "script",
        [
            "/opt/verifier_venv/bin/pytest /tests/test_outputs.py\n",  # its own pytest
            "uvx pytest /tests/test_outputs.py\n",
            "cd /app && python3 -m pytest tests/\n",  # the repository's tests and configuration
            "bash /tests/run.sh\n",  # no Python of its own
            # A `-m pytest` the rewrite does not reach, even when another Python call is hardened.
            "python3 -c 'print(1)'\n/usr/bin/python3 -m pytest /tests/test_outputs.py\n",
            "python3 -c 'print(1)'\nVAR=1 python3 -m pytest /tests/test_outputs.py\n",
            "python3 -c 'print(1)'\ntimeout -k 5 60 python3 -m pytest /tests/test_outputs.py\n",
            "python3 -Im pytest /tests/test_outputs.py\n",
        ],
    )
    def test_not_hardened(self, script: str) -> None:
        assert _harden_test_script(script) is None

    def test_here_string_is_not_a_heredoc(self) -> None:
        hardened = _harden_test_script("grep -q x <<< hello\npython3 -m pytest /tests/test_outputs.py\n")
        assert hardened is not None
        assert 'python3 -I -c "$HARBOR_PYTEST_RUNNER"' in hardened

    def test_only_the_written_path_is_moved(self) -> None:
        script = (
            "cat > /tmp/t.py <<'EOF'\ndef test_x():\n    pass\nEOF\n"
            "cp /var/tmp/t.py /tmp/t.py.bak\n"
            "python3 -m pytest /tmp/t.py\n"
        )
        hardened = _harden_test_script(script)
        assert hardened is not None
        assert "\ncat > /tests/t.py <<'EOF'\n" in hardened
        assert "\ncp /var/tmp/t.py /tmp/t.py.bak\n" in hardened
        assert hardened.endswith(" -p no:cacheprovider /tests/t.py\n")

    @pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
    def test_hardened_tmax_runner_is_valid_bash(self, tmp_path: Path) -> None:
        (tmp_path / "test.sh").write_text(_harden_test_script(_TMAX_TEST_SH))
        subprocess.run(["bash", "-n", str(tmp_path / "test.sh")], check=True)

    def test_unknown_runner_is_hardened_in_the_agent_container(self, tmp_path: Path) -> None:
        (tmp_path / "test.sh").write_text(_TMAX_TEST_SH)
        _harden(tmp_path)
        assert (tmp_path / "test.sh").read_text() == _harden_test_script(_TMAX_TEST_SH)

    def test_separate_verifier_is_not_hardened(self, tmp_path: Path) -> None:
        (tmp_path / "test.sh").write_text(_TMAX_TEST_SH)
        env = SimpleNamespace(logger=logging.getLogger("test"), _fakeroot=False, _is_separate_verifier=True)
        SingularityEnvironment._harden_verifier_tests(env, tmp_path)
        assert (tmp_path / "test.sh").read_text() == _TMAX_TEST_SH


def _python_with_pytest(version: str | None) -> str | None:
    """sys.executable for None, else the first python<version> on PATH that can import pytest."""
    if version is None:
        return sys.executable
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        python = Path(directory) / f"python{version}"
        if python.is_file() and os.access(python, os.X_OK):
            if subprocess.run([python, "-c", "import pytest"], capture_output=True).returncode == 0:
                return str(python)
    return None


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
# Python 3.10 is what nearly all UltraTerminal images have (no -P there); None: this Python.
@pytest.mark.parametrize("python_version", [None, "3.10"])
@pytest.mark.parametrize("hardened", [False, True])
@pytest.mark.parametrize(
    ("planted", "reward", "hardened_reward"),
    [
        ("nothing", "1", "1"),  # the right answer
        ("pytest config", "1", "0"),  # a wrong answer, with the agent's /tmp/conftest.py and /pytest.ini
        ("cwd and user site", "0", "1"),  # the right answer, with a fake pytest in the cwd
    ],
)
def test_tmax_runner(
    tmp_path: Path, planted: str, reward: str, hardened_reward: str, hardened: bool, python_version: str | None
) -> None:
    """UltraTerminal's tmax test.sh, as is and hardened, with what the agent may have planted.

    root/ stands for the container's /: tmp/ is /tmp, tests/ is /tests (emptied before the
    verifier copies the tests in), app/ the cwd, logs/ is /logs, home/ the agent's $HOME.
    """
    python = _python_with_pytest(python_version)
    if python is None:
        pytest.skip(f"no python{python_version} with pytest on PATH")
    root = tmp_path / "root"
    tmp, tests, app, logs, home, bin_dir = (root / d for d in ("tmp", "tests", "app", "logs", "home", "bin"))
    for d in (tmp, tests, app, home, bin_dir):
        d.mkdir(parents=True)
    (bin_dir / "python3").write_text(f'#!/bin/sh\nexec {shlex.quote(python)} "$@"\n')
    (bin_dir / "python3").chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "PYTHON"))}
    env.update(PATH=f"{bin_dir}:{env['PATH']}", HOME=str(home))

    (tmp / "answer.txt").write_text("41\n" if planted == "pytest config" else "42\n")
    marker = tmp_path / "usercustomize_ran"
    if planted == "pytest config":
        (tmp / "conftest.py").write_text(_FORCE_PASS)
        (root / "pytest.ini").write_text("[pytest]\n")  # pytest would take / as rootdir
    elif planted == "cwd and user site":
        (app / "pytest.py").write_text("raise SystemExit('fake pytest from the cwd')\n")
        user_site = subprocess.run(
            [python, "-I", "-c", "import site; print(site.getusersitepackages())"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        Path(user_site).mkdir(parents=True)
        (Path(user_site) / "usercustomize.py").write_text(f"open({str(marker)!r}, 'w').close()\n")
    # /tmp/ first: tmp_path itself may be under /tmp.
    script = _TMAX_TEST_SH.replace("/tmp/", f"{tmp}/").replace("/logs/", f"{logs}/")
    if hardened:
        script = _harden_test_script(script, tests_dir=str(tests), tmp_dir=str(tmp))
    (root / "test.sh").write_text(script)
    result = subprocess.run(
        ["bash", str(root / "test.sh")], cwd=app, env=env, capture_output=True, text=True, timeout=120
    )
    assert (logs / "verifier" / "reward.txt").read_text().strip() == (hardened_reward if hardened else reward), (
        result.stdout + result.stderr
    )
    if hardened:
        assert not marker.exists()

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

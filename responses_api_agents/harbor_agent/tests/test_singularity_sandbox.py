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
"""What the container shows of the host: workdir on the scratch, host name, shell prompt."""

import asyncio
import logging
import os
import pwd
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from responses_api_agents.harbor_agent.custom_envs.singularity import singularity
from responses_api_agents.harbor_agent.custom_envs.singularity.singularity import (
    _CONTAINER_HOSTNAME,
    _HOST_PATH_ENV_VARS,
    _SHELL_PROFILE,
    _SHELL_RC,
    SingularityEnvironment,
)


def _exec_env(tmp_path: Path, workdir: str, scratch_workdir: bool, fakeroot: bool = False) -> SimpleNamespace:
    """The attributes _singularity_exec_args reads, for a container that is never started."""
    trial = tmp_path / "trial"
    return SimpleNamespace(
        environment_dir=tmp_path / "environment",
        trial_paths=SimpleNamespace(verifier_dir=trial / "verifier", agent_dir=trial / "agent"),
        _staging_dir=tmp_path / "staging",
        _singularity_no_mount=None,
        _remove_scratch_dir=lambda: None,
        _scratch_base=str(tmp_path / "scratch" / "base"),
        _scratch_workdir=scratch_workdir,
        _fakeroot=fakeroot,
        _workdir=workdir,
    )


def _scratch_paths(args: list[str]) -> list[str]:
    """The container paths given to --scratch."""
    return [args[i + 1] for i, a in enumerate(args) if a == "--scratch"]


class TestScratchWorkdir:
    def test_workdir_on_scratch(self, tmp_path: Path) -> None:
        env = _exec_env(tmp_path, "/app", scratch_workdir=True)
        args = SingularityEnvironment._singularity_exec_args(env)
        home = pwd.getpwuid(os.getuid()).pw_dir
        assert _scratch_paths(args) == ["/tmp", home, "/app"]
        # The base directory is created, and the container's scratch is a new directory in it.
        assert env._scratch_dir.parent == tmp_path / "scratch" / "base"
        assert args[args.index("-W") + 1] == str(env._scratch_dir)

    def test_off_by_default_in_overlay(self, tmp_path: Path) -> None:
        args = SingularityEnvironment._singularity_exec_args(_exec_env(tmp_path, "/app", scratch_workdir=False))
        assert "/app" not in _scratch_paths(args)

    @pytest.mark.parametrize("workdir", ["/", "/tmp", "/tmp/work", "/root", "/root/project"])
    def test_root_or_already_on_scratch(self, tmp_path: Path, workdir: str) -> None:
        env = _exec_env(tmp_path, workdir, scratch_workdir=True, fakeroot=True)
        assert _scratch_paths(SingularityEnvironment._singularity_exec_args(env)) == ["/tmp", "/root"]


def test_isolated_container_has_its_own_hostname(monkeypatch: pytest.MonkeyPatch) -> None:
    """The isolated container runs with --hostname, and its /etc/hosts maps that name."""
    seen = {}

    async def fake_exec(*cmd, **kwargs):
        seen["cmd"] = list(cmd)
        raise RuntimeError("not started")

    monkeypatch.setattr(singularity.asyncio, "create_subprocess_exec", fake_exec)
    with tempfile.TemporaryDirectory(prefix="hbt-", dir="/tmp") as d:
        env = SimpleNamespace(
            _socket_base=d,
            task_env_config=SimpleNamespace(allow_internet=False),
            logger=logging.getLogger("test"),
            _singularity_exec_args=lambda: [],
            _sif_path=Path("image.sif"),
            _bootstrap_cmd=lambda server_args: ["bootstrap", *server_args],
        )
        with pytest.raises(RuntimeError, match="not started"):
            asyncio.run(SingularityEnvironment._start_isolated_server(env))
        hosts = (env._run_dir / "hosts").read_text()
    cmd = seen["cmd"]
    assert cmd[cmd.index("--hostname") + 1] == _CONTAINER_HOSTNAME
    assert hosts.splitlines()[0].split()[1:] == ["localhost", "localhost.localdomain", _CONTAINER_HOSTNAME]


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("shell_args", [["--login", "-i"], ["-i"]], ids=["login", "interactive"])
def test_prompt_from_startup_files(tmp_path: Path, shell_args: list[str]) -> None:
    """With the files bootstrap copies into $HOME, login and interactive shells show user@sandbox."""
    (tmp_path / ".bashrc").write_text(_SHELL_RC)
    (tmp_path / ".bash_profile").write_text(_SHELL_PROFILE)
    r = subprocess.run(
        ["bash", *shell_args, "-c", 'printf "%s" "$PS1"'],
        env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "TERM": "dumb"},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r.stdout == "user@sandbox:\\w\\$ "


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_bootstrap_removes_host_paths() -> None:
    """The variables Singularity sets with host paths are gone after the bootstrap's unset."""
    host = {v: "/leonardo_scratch/host/path" for v in _HOST_PATH_ENV_VARS}
    r = subprocess.run(
        ["bash", "-c", f"unset {' '.join(_HOST_PATH_ENV_VARS)}; env"],
        env={"PATH": "/usr/bin:/bin", "SINGULARITY_NAME": "image.sif", **host},
        capture_output=True,
        text=True,
        timeout=30,
    )
    names = {line.split("=", 1)[0] for line in r.stdout.splitlines()}
    assert not names & set(_HOST_PATH_ENV_VARS)
    assert "SINGULARITY_NAME=image.sif" in r.stdout
    assert set(_HOST_PATH_ENV_VARS) >= {"SINGULARITY_BIND", "SINGULARITY_CONTAINER"}

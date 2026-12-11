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
"""What the container shows of the host: workdir on the scratch, host name, user, shell prompt."""

import asyncio
import logging
import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from responses_api_agents.harbor_agent.custom_envs.singularity import singularity
from responses_api_agents.harbor_agent.custom_envs.singularity.singularity import (
    _CONTAINER_HOME,
    _CONTAINER_HOSTNAME,
    _CONTAINER_USER,
    _HOST_PATH_ENV_VARS,
    _SHELL_PROFILE,
    _SHELL_RC,
    SingularityEnvironment,
    _group_file,
    _passwd_file,
    _resolve_dockerfile_workdir,
    _rmtree_writable,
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
        assert _scratch_paths(args) == ["/tmp", _CONTAINER_HOME, "/app"]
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

    def test_workdir_under_neutral_home(self, tmp_path: Path) -> None:
        env = _exec_env(tmp_path, f"{_CONTAINER_HOME}/project", scratch_workdir=True)
        assert _scratch_paths(SingularityEnvironment._singularity_exec_args(env)) == ["/tmp", _CONTAINER_HOME]


def _binds(args: list[str]) -> dict[str, str]:
    """Container path -> host path of the -B options."""
    pairs = [args[i + 1].split(":") for i, a in enumerate(args) if a == "-B"]
    return {p[1]: p[0] for p in pairs}


class TestIdentity:
    def test_without_fakeroot_hostname_hosts_passwd_group(self, tmp_path: Path) -> None:
        args = SingularityEnvironment._singularity_exec_args(_exec_env(tmp_path, "/app", scratch_workdir=True))
        assert args[args.index("--hostname") + 1] == _CONTAINER_HOSTNAME
        binds = _binds(args)
        for name in ("hosts", "passwd", "group"):
            assert binds[f"/etc/{name}"] == str(tmp_path / "staging" / name)
        assert all(a.endswith(":ro") for i, a in enumerate(args) if i and args[i - 1] == "-B" and "/etc/" in a)

    def test_fakeroot_keeps_image_passwd(self, tmp_path: Path) -> None:
        args = SingularityEnvironment._singularity_exec_args(_exec_env(tmp_path, "/app", True, fakeroot=True))
        assert args[args.index("--hostname") + 1] == _CONTAINER_HOSTNAME
        assert "/etc/hosts" in _binds(args)
        assert "/etc/passwd" not in _binds(args) and "/etc/group" not in _binds(args)

    def test_isolated_path_adds_no_second_hostname(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """--hostname comes from _singularity_exec_args, shared with the non-isolated path."""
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
                _singularity_exec_args=lambda: ["--hostname", _CONTAINER_HOSTNAME],
                _sif_path=Path("image.sif"),
                _bootstrap_cmd=lambda server_args: ["bootstrap", *server_args],
            )
            with pytest.raises(RuntimeError, match="not started"):
                asyncio.run(SingularityEnvironment._start_isolated_server(env))
        assert seen["cmd"].count("--hostname") == 1
        assert "/etc/hosts" not in " ".join(seen["cmd"])

    def test_passwd_and_group_files(self) -> None:
        passwd = {line.split(":")[0]: line.split(":") for line in _passwd_file(1234, 5678).splitlines()}
        assert passwd[_CONTAINER_USER] == [_CONTAINER_USER, "x", "1234", "5678", "", _CONTAINER_HOME, "/bin/bash"]
        assert passwd["root"][2] == "0"
        group = {line.split(":")[0]: line.split(":") for line in _group_file(5678).splitlines()}
        assert group[_CONTAINER_USER][2] == "5678"
        assert group["root"][2] == "0"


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
def test_login_shell_still_reads_profile(tmp_path: Path) -> None:
    """What an installer appends to ~/.profile reaches the login shell, and the prompt stays ours."""
    (tmp_path / ".bashrc").write_text(_SHELL_RC)
    (tmp_path / ".bash_profile").write_text(_SHELL_PROFILE)
    (tmp_path / ".profile").write_text("export FROM_PROFILE=1\nPS1='other$ '\n")
    r = subprocess.run(
        ["bash", "--login", "-i", "-c", 'printf "%s|%s" "$FROM_PROFILE" "$PS1"'],
        env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "TERM": "dumb"},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r.stdout == "1|user@sandbox:\\w\\$ "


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


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores permissions")
def test_rmtree_writable_removes_read_only_dirs(tmp_path: Path) -> None:
    """Directories made read-only (chmod 555) or unreadable (000) are removed with their contents."""
    scratch = tmp_path / "singularity_scratch_x"
    (scratch / "app" / "ro").mkdir(parents=True)
    (scratch / "app" / "ro" / "out.txt").write_text("x")
    (scratch / "app" / "closed").mkdir()
    (scratch / "app" / "closed" / "f").write_text("y")
    (scratch / "app" / "ro").chmod(stat.S_IRUSR | stat.S_IXUSR)
    (scratch / "app" / "closed").chmod(0)
    _rmtree_writable(scratch)
    assert not scratch.exists()


class TestDockerfileWorkdir:
    @pytest.mark.parametrize(
        ("dockerfile", "expected"),
        [
            ("FROM x\nWORKDIR /app\n", "/app"),
            ("FROM x\nWORKDIR /app/\n", "/app"),
            ("FROM x\nWORKDIR app\n", "/app"),
            ("FROM x\nWORKDIR /srv\nWORKDIR app\n", "/srv/app"),
            ("FROM x\nWORKDIR /srv\nWORKDIR ../app\n", "/app"),
            ('FROM x\nWORKDIR "/app"\n', "/app"),
            ("FROM x AS build\nWORKDIR /build\nFROM y\nWORKDIR app\n", "/app"),
            ("FROM x AS build\nWORKDIR /build\nFROM y\nRUN true\n", None),
            ("FROM x\nworkdir /lower\n", "/lower"),
            ("FROM x\n", None),
        ],
    )
    def test_resolved(self, tmp_path: Path, dockerfile: str, expected: str | None) -> None:
        path = tmp_path / "Dockerfile"
        path.write_text(dockerfile)
        assert _resolve_dockerfile_workdir(path) == expected

    @pytest.mark.parametrize("value", ["$APP_HOME", "${HOME}/app"])
    def test_variable_falls_back_to_app(self, tmp_path: Path, value: str) -> None:
        path = tmp_path / "Dockerfile"
        path.write_text(f"FROM x\nWORKDIR {value}\n")
        with pytest.raises(ValueError, match="variable"):
            _resolve_dockerfile_workdir(path)
        env = SimpleNamespace(_workdir_override=None, _dockerfile_path=path, logger=logging.getLogger("test"))
        assert SingularityEnvironment._resolve_workdir(env) == "/app"

    @pytest.mark.parametrize(("override", "expected"), [("/work/", "/work"), ("work", "/work"), (" /w ", "/w")])
    def test_override_is_absolute(self, tmp_path: Path, override: str, expected: str) -> None:
        env = SimpleNamespace(_workdir_override=override, _dockerfile_path=tmp_path / "none")
        assert SingularityEnvironment._resolve_workdir(env) == expected

    def test_no_dockerfile(self, tmp_path: Path) -> None:
        env = SimpleNamespace(_workdir_override=None, _dockerfile_path=tmp_path / "none")
        assert SingularityEnvironment._resolve_workdir(env) == "/app"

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
"""
Singularity/Apptainer environment for running tasks on HPC clusters.

This environment converts Docker images to Singularity .sif format and
runs a FastAPI server inside the container to handle command execution.
"""

import asyncio
import asyncio.subprocess
import fcntl
import hashlib
import json
import os
import pwd
import shutil
import signal
import socket
import subprocess
import tempfile
from pathlib import Path

import httpx
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.models.environment_type import EnvironmentType
from harbor.models.task.config import EnvironmentConfig
from harbor.models.trial.paths import EnvironmentPaths, TrialPaths


# [CUSTOM] SHA-256 of the task test runners that _harden_verifier_tests replaces: the
# datagen-flash universal runner (Nemotron-Terminal-Synthetic-Tasks), shared by every task
# of the agentic mix. Any other test.sh runs unchanged.
_KNOWN_TEST_RUNNERS_SHA256 = frozenset({"d5f0f385ea3becba62eae7b657c827effb6b9466cc7534880b07f7d7253c4962"})
# [CUSTOM] Starts pytest for _HARDENED_TEST_RUNNER, under `python3 -P -s`. The pytest plugins
# are the ones found before the agent's user site joins sys.path (the image's and those the
# verifier installed); plugin autoloading is off only while this pytest configures itself, so
# processes the tests start see the environment unchanged.
_PYTEST_RUNNER = """\
import importlib.metadata, os, site, sys

plugins = sorted({ep.value.split(":")[0] for ep in importlib.metadata.entry_points(group="pytest11")})
sys.path += [site.getusersitepackages(), os.getcwd()]
autoload = os.environ.get("PYTEST_DISABLE_PLUGIN_AUTOLOAD")
os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
import pytest


class RestoreAutoload:
    @pytest.hookimpl(tryfirst=True)
    def pytest_configure(self, config):
        if autoload is None:
            os.environ.pop("PYTEST_DISABLE_PLUGIN_AUTOLOAD", None)
        else:
            os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = autoload


args = [arg for plugin in plugins for arg in ("-p", plugin)] + sys.argv[1:]
raise SystemExit(pytest.main(args, plugins=[RestoreAutoload()]))
"""
# [CUSTOM] What _harden_verifier_tests puts in place of a known runner: the same steps,
# messages and reward, with pip and pytest run so that nothing the agent wrote stands in for
# the verifier's own tools (see _prepare_verifier_upload).
_HARDENED_TEST_RUNNER = (
    r"""#!/bin/bash

# Universal test runner for datagen-flash tasks
# This script installs test dependencies and runs pytest
# [harbor_agent] Hardened copy written by SingularityEnvironment._harden_verifier_tests.

set -e

# Check if we're in a valid working directory
if [ "$PWD" = "/" ]; then
    echo "Error: No working directory set. Please set a WORKDIR in your Dockerfile before running this script."
    exit 1
fi

# pip runs with a new, empty $HOME: it reads none of the agent's pip configuration and does
# not see the agent's user site, so a package planted there cannot pass for "already
# satisfied". What the image lacks is installed in that new user site (on PYTHONPATH below).
VERIFIER_HOME="$(mktemp -d /tmp/verifier_home.XXXXXXXX)"
VERIFIER_SITE="$(HOME="$VERIFIER_HOME" python3 -I -c 'import site; print(site.getusersitepackages())')"

# Install pytest and CTRF plugin (the images already have both: pip leaves them there)
echo "Installing pytest..."
HOME="$VERIFIER_HOME" pip install --break-system-packages --quiet pytest pytest-json-ctrf

# Install additional test dependencies if specified
# Format: One package per line in /tests/test_requirements.txt
if [ -f /tests/test_requirements.txt ]; then
    echo "Installing test dependencies from /tests/test_requirements.txt..."
    while IFS= read -r package || [[ -n "$package" ]]; do
        # Skip empty lines and comments
        [[ -z "$package" || "$package" =~ ^# ]] && continue
        echo "  Installing: $package"
        HOME="$VERIFIER_HOME" pip install --break-system-packages "$package" || echo "Warning: Failed to install $package"
    done < /tests/test_requirements.txt
    echo "Test dependencies installed."
fi

# Create logs directory if it doesn't exist
mkdir -p /logs/verifier

# Run pytest with CTRF output format
echo "Running pytest..."
# -P: the working directory is not put first on sys.path; -s: the agent's user site is not
# loaded at startup (no usercustomize.py, no .pth code). The runner appends both at the end of
# sys.path instead: the agent's code and packages stay importable but cannot shadow the
# stdlib, pytest or the image's packages. -c /dev/null and --confcutdir=/tests: no pytest.ini
# or conftest.py from / (writable by the agent) is read; --rootdir=/tests keeps the test ids
# (-rA, ctrf.json) as they were, not relative to /dev.
PYTEST_RUNNER=$(cat <<'PY'
"""
    + _PYTEST_RUNNER
    + r"""PY
)

# Disable set -e for pytest to allow capturing exit code for reward logic
set +e
PYTHONPATH="$VERIFIER_SITE${PYTHONPATH:+:$PYTHONPATH}" python3 -P -s -c "$PYTEST_RUNNER" \
    -c /dev/null --rootdir=/tests --confcutdir=/tests --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA
PYTEST_EXIT=$?
set -e

# Write reward based on test result
if [ $PYTEST_EXIT -eq 0 ]; then
  echo "All tests passed!"
  echo 1 > /logs/verifier/reward.txt
else
  echo "Some tests failed."
  echo 0 > /logs/verifier/reward.txt
fi

exit $PYTEST_EXIT
"""
)
# [CUSTOM] Written by SingularityEnvironment.stop() into the trial dir, read by harbor_agent/app.py.
ENVIRONMENT_METRICS_FILENAME = "environment_metrics.json"


class MemoryLimitExceededError(Exception):
    """Raised when a container exceeds its memory limit."""

    pass


def _process_tree(root_pid: int) -> set[int]:
    """PIDs of root_pid and all its descendants, walking /proc/<pid>/task/*/children."""
    pids: set[int] = set()
    to_visit = [root_pid]
    while to_visit:
        current = to_visit.pop()
        if current in pids:
            continue
        pids.add(current)
        try:
            for tid_dir in Path(f"/proc/{current}/task").iterdir():
                try:
                    to_visit.extend(int(c) for c in (tid_dir / "children").read_text().split() if c.isdigit())
                except OSError:
                    pass
        except OSError:
            pass
    return pids


def _process_memory(pid: int) -> int:
    """Memory of one process in bytes: PSS if available, else RSS, else 0."""
    try:
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            if line.startswith("Pss:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        return int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return 0


def _process_cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
    except OSError:
        return "?"


class SingularityEnvironment(BaseEnvironment):
    """
    Singularity-based environment for HPC clusters.

    This environment:
    1. Pulls Docker images and converts them to .sif format
    2. Runs a FastAPI server inside the container for command execution
    3. Uses bind mounts for file transfer

    Optional kwargs (via harbor_environment_kwargs):
        singularity_image_cache_dir: Path to cache .sif files
        singularity_no_mount: Comma-separated mount types to suppress
            (default "home,tmp,bind-paths"). Use "" to allow all Singularity mounts.
        singularity_fakeroot: Whether to pass --fakeroot to singularity exec (default True,
            matches prior unconditional behavior). [CUSTOM] Set to False on clusters
            where unprivileged user namespaces are disabled -- --fakeroot needs them
            and fails with "Failed to create user namespace: maximum number of user
            namespaces exceeded" otherwise. Removing only this flag (keeping
            --writable-tmpfs --containall --pid) succeeds unprivileged. Losing --fakeroot
            means the container's process runs as the real host UID instead of a
            root-mapped one, so anything that writes to root-owned paths at runtime
            will fail -- see docs/infrastructure/engineering-notes/ (harbor section) for
            the concrete consequence found in a real task's tests/test.sh and the
            mitigation. [CUSTOM] The verifier hardening (_harden_verifier_tests) needs it
            False: it relies on the image's files being read-only to the agent. With
            --fakeroot the agent is root in the container and can replace the image's
            pytest or site-packages. On Leonardo (CINECA), SingularityPRO's --fakeroot
            fails (user namespaces are disabled); Apptainer's works on compute nodes but,
            with no /etc/subuid entries, maps a single uid and emulates every other one
            with libfakeroot: a process "switched" to another uid is still root to the
            kernel, so agent and verifier cannot run as different users either.
        singularity_scratch_dir: [CUSTOM] Host directory under which each container gets
            its own fresh scratch directory (default: the system temp dir, i.e. $TMPDIR or
            /tmp). The container's /tmp and $HOME live there instead of in the
            --writable-tmpfs overlay, which is capped at 64 MiB ("sessiondir max size") and
            was filled by the verifier's `pip install` of test dependencies (ENOSPC). The
            directory is new for every container and removed in stop(), so nothing is
            shared between trials, and the host $HOME is never touched.
        workdir: Container working directory override.
    """

    def __init__(
        self,
        environment_dir: Path,
        environment_name: str,
        session_id: str,
        trial_paths: TrialPaths,
        task_env_config: EnvironmentConfig,
        singularity_image_cache_dir: Path | str | None = None,
        singularity_force_pull: bool = False,
        singularity_no_mount: str | None = None,
        singularity_fakeroot: bool = True,
        singularity_scratch_dir: Path | str | None = None,
        workdir: str | None = None,
        *args,
        **kwargs,
    ):
        self._fakeroot = singularity_fakeroot
        self._scratch_base = str(singularity_scratch_dir) if singularity_scratch_dir else None
        if singularity_image_cache_dir:
            self._image_cache_dir = Path(singularity_image_cache_dir)
        else:
            self._image_cache_dir = Path(tempfile.mkdtemp(prefix="singularity_cache_"))

        self._force_pull = singularity_force_pull
        self._singularity_no_mount = singularity_no_mount
        self._workdir_override = workdir

        super().__init__(
            environment_dir=environment_dir,
            environment_name=environment_name,
            session_id=session_id,
            trial_paths=trial_paths,
            task_env_config=task_env_config,
            *args,
            **kwargs,
        )

        self._server_process: asyncio.subprocess.Process | None = None
        self._server_port: int | None = None
        self._staging_dir: Path | None = None
        self._scratch_dir: Path | None = None
        self._sif_path: Path | None = None
        self._stream_task: asyncio.Task | None = None
        self._memory_watchdog_task: asyncio.Task | None = None
        self._http_client: httpx.AsyncClient | None = None

        self._memory_limit_bytes = self.task_env_config.memory_mb * 1024 * 1024
        self._memory_limit_exceeded: str | None = None
        # [CUSTOM] Processes that existed when the server became ready (Singularity runtime
        # parent, sinit, bootstrap/_hbexec server, anything setup.sh left running). The
        # memory watchdog never picks them as OOM victims.
        self._protected_pids: set[int] = set()
        # [CUSTOM] Processes the memory watchdog killed (pid, cmdline, MB), for logs/metrics.
        self._memory_kills: list[tuple[int, str, int]] = []

        self._workdir = self._resolve_workdir()

    @staticmethod
    def type() -> EnvironmentType:
        return EnvironmentType.SINGULARITY

    @property
    def is_mounted(self) -> bool:
        return True

    @property
    def supports_gpus(self) -> bool:
        return False

    @property
    def can_disable_internet(self) -> bool:
        return False

    @property
    def _is_sif_image(self) -> bool:
        """True when docker_image points to a pre-built .sif file."""
        return bool(self.task_env_config.docker_image and self.task_env_config.docker_image.endswith(".sif"))

    @property
    def _dockerfile_path(self) -> Path:
        return self.environment_dir / "Dockerfile"

    def _validate_definition(self):
        """Validate that required files and configuration exist."""
        if not self.task_env_config.docker_image:
            raise ValueError(
                "Singularity environment requires 'docker_image' in task.toml [environment]. "
                "Set it to a Docker image name (e.g. 'ubuntu:22.04') or a .sif file path."
            )

        if self._is_sif_image:
            sif_path = Path(self.task_env_config.docker_image)
            if not sif_path.exists():
                raise FileNotFoundError(
                    f".sif file not found: {sif_path}. Please convert Docker images to .sif format first."
                )
            self.logger.debug(f"Using pre-built .sif image: {sif_path}")

    def _resolve_workdir(self) -> str:
        """Resolve container workdir: kwarg > Dockerfile WORKDIR > default."""
        if self._workdir_override and self._workdir_override.strip():
            return self._workdir_override.strip()
        if self._dockerfile_path.exists():
            workdir = "/app"
            try:
                with open(self._dockerfile_path, "r") as f:
                    for line in f:
                        line = line.strip()
                        if line.upper().startswith("WORKDIR "):
                            workdir = line.split(None, 1)[1].strip()
            except Exception:
                pass
            return workdir
        return "/app"

    def _reserve_port(self) -> tuple[socket.socket, int]:
        """Reserve a free port by keeping the socket bound.

        Returns a tuple of (socket, port). The caller must close the socket
        when ready to use the port, minimizing the race condition window.

        Uses SO_REUSEADDR so the port can be immediately reused after closing.
        """
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 0))  # Bind to loopback, random port
        s.listen(1)
        port = s.getsockname()[1]
        return s, port

    async def _convert_docker_to_sif(self, docker_image: str) -> Path:
        """Convert a Docker image to Singularity .sif format.

        Uses file locking to prevent race conditions when multiple concurrent
        tasks try to convert the same image simultaneously.
        """
        # Create safe filename
        safe_name = docker_image.replace("/", "_").replace(":", "_")
        sif_path = self._image_cache_dir / f"{safe_name}.sif"
        lock_path = self._image_cache_dir / f"{safe_name}.sif.lock"

        # Create cache directory if needed
        self._image_cache_dir.mkdir(parents=True, exist_ok=True)

        # Quick check before acquiring lock (optimization for cached images)
        if not self._force_pull and sif_path.exists():
            self.logger.debug(f"Using cached Singularity image: {sif_path}")
            return sif_path

        # Acquire file lock to prevent concurrent conversions
        self.logger.debug(f"Acquiring lock for image conversion: {docker_image}")
        lock_file = open(lock_path, "w")
        try:
            # Run blocking flock in thread executor to avoid blocking event loop
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, lambda: fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX))
            self.logger.debug(f"Lock acquired for: {docker_image}")

            # Handle force pull - delete existing .sif if requested
            if self._force_pull and sif_path.exists():
                self.logger.debug(f"Force pull enabled, removing cached image: {sif_path}")
                sif_path.unlink()

            # Double-check after acquiring lock (another process may have created it)
            if sif_path.exists():
                self.logger.debug(f"Using cached Singularity image (created by another process): {sif_path}")
                return sif_path

            self.logger.info(f"Converting Docker image to Singularity: {docker_image}")

            # Ensure image has a tag
            if ":" not in docker_image:
                docker_image = f"{docker_image}:latest"

            # Use a temporary file for pulling, then rename atomically
            tmp_sif_path = self._image_cache_dir / f"{safe_name}.sif.tmp.{self.session_id}"

            # Pull from Docker registry
            cmd = ["singularity", "pull", str(tmp_sif_path), f"docker://{docker_image}"]

            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            stdout, stderr = await process.communicate()

            if process.returncode != 0:
                # Clean up failed temporary file
                if tmp_sif_path.exists():
                    tmp_sif_path.unlink()
                error_msg = stderr.decode(errors="replace")
                raise RuntimeError(f"Failed to convert Docker image: {error_msg}")

            # Atomically rename temp file to final path
            tmp_sif_path.rename(sif_path)

            self.logger.info(f"Created Singularity image: {sif_path}")
            return sif_path
        finally:
            # Release the lock
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            lock_file.close()

    async def _start_server(self) -> None:
        """Start the FastAPI server inside the Singularity container.

        Uses port reservation with retry logic to handle race conditions where
        another process might grab the port between reservation and binding.
        """
        # Create staging directory for file transfers (done once, outside retry loop)
        self._staging_dir = Path(tempfile.mkdtemp(prefix="singularity_staging_"))
        self._staging_dir.chmod(0o755)

        # Copy server.py to staging with a non-obvious name to avoid being killed
        server_script = Path(__file__).parent / "server.py"
        staging_server = self._staging_dir / "_hbexec.py"
        shutil.copy(server_script, staging_server)

        # Create bootstrap script: run task setup once, then start server.
        # Server is invoked as "_hbexec.py" (non-obvious name so agent kill commands
        # like "pkill -f server.py" don't match). Python is resolved inside bootstrap
        # (venv/conda/system) and exec'd so the process can have a different name.
        bootstrap_script = self._staging_dir / "bootstrap.sh"
        bootstrap_script.write_text(
            "#!/bin/bash\n"
            "# Harbor server bootstrap - minimal plumbing then start server.\n"
            "# First arg is WORKDIR (container cwd), rest are server args.\n"
            'export WORKDIR="${1:-/app}"; shift\n'
            'export HARBOR_STAGING="/staging/env_files"\n'
            "\n"
            'mkdir -p "$WORKDIR"\n'
            "# [CUSTOM] tmux socket dir in /, outside the workdir: tests check what the agent left\n"
            "# in /app (e.g. no directories but output/), and some tasks ask it to clean up /tmp.\n"
            'export TMUX_TMPDIR="/.tmux-sockets"\n'
            'mkdir -p "$TMUX_TMPDIR"\n'
            "\n"
            "# [CUSTOM] Deliver the task's environment files into the workdir, as the Dockerfile's\n"
            "# `COPY files/ /app/` would: the shared category images do not bake them in.\n"
            "# The copy lives in the container's writable tmpfs, so the model works on its own\n"
            "# copy and never edits the task store bind-mounted at $HARBOR_STAGING.\n"
            "# Entry by entry: `cp -a src/. dst/` would also try to set the workdir's own\n"
            "# timestamps, which fails on a root-owned image dir.\n"
            'if [ -d "$HARBOR_STAGING" ]; then\n'
            '    find "$HARBOR_STAGING" -mindepth 1 -maxdepth 1 -exec cp -a {} "$WORKDIR"/ \\;\n'
            "fi\n"
            "\n"
            "# Run task-specific setup from staging (the files above are already in the workdir)\n"
            'if [ -f "$HARBOR_STAGING/setup.sh" ]; then\n'
            '    echo "[harbor] Running task setup.sh..." >&2\n'
            '    bash "$HARBOR_STAGING/setup.sh"\n'
            "fi\n"
            "\n"
            "# Find a Python with uvicorn available\n"
            'PYTHON_EXEC=""\n'
            'for cand in "$(command -v python3 2>/dev/null)" "${WORKDIR}/.venv/bin/python3" "/usr/bin/python3" "/opt/conda/bin/python3" "/opt/miniconda3/bin/python3"; do\n'
            '  if [ -n "$cand" ] && [ -x "$cand" ] && "$cand" -c "import uvicorn" 2>/dev/null; then\n'
            '    PYTHON_EXEC="$cand"; break\n'
            "  fi\n"
            "done\n"
            'if [ -z "$PYTHON_EXEC" ]; then\n'
            '  echo "[harbor] Error: no python3 with uvicorn found. Install in Dockerfile or setup.sh" >&2\n'
            "  exit 1\n"
            "fi\n"
            "# Resolve to absolute path so Python finds venv site-packages\n"
            'if [ "${PYTHON_EXEC#/}" = "$PYTHON_EXEC" ]; then\n'
            '  PYTHON_EXEC="$(cd "$(dirname "$PYTHON_EXEC")" && pwd)/$(basename "$PYTHON_EXEC")"\n'
            "fi\n"
            'exec "$PYTHON_EXEC" "$@"\n'
        )
        bootstrap_script.chmod(0o755)

        # Try to start server with retry logic for port conflicts
        max_port_retries = 3
        last_error = None

        for port_attempt in range(max_port_retries):
            # Reserve a port - keeps socket bound to minimize race window
            reserved_socket, port = self._reserve_port()
            self._server_port = port

            # Build singularity command
            # Note: --memory and --cpus flags are NOT used because they require cgroups
            # support (systemd running as init), which is typically not available on HPC
            # clusters. Resource limits should be enforced at the SLURM level instead
            # (via --mem, --cpus-per-task in sbatch/srun).
            # Mount task environment/files so setup.sh can run before server (e.g. install Python/uvicorn)
            env_files_dir = self.environment_dir / "files"
            bind_mounts = [
                "-B",
                f"{self._staging_dir}:/staging",
                "-B",
                f"{self.trial_paths.verifier_dir}:{EnvironmentPaths.verifier_dir}",
                "-B",
                f"{self.trial_paths.agent_dir}:{EnvironmentPaths.agent_dir}",
            ]
            if env_files_dir.exists():
                bind_mounts.extend(["-B", f"{env_files_dir}:/staging/env_files:ro"])
            # --no-mount: default home,tmp,bind-paths so host $HOME is not mounted
            # (avoid altering host .bashrc/.bash_profile). Override via
            # harbor_environment_kwargs singularity_no_mount (use "" to allow all mounts).
            no_mount_args: list[str] = []
            singularity_no_mount = self._singularity_no_mount
            if singularity_no_mount is None:
                singularity_no_mount = "home,tmp,bind-paths"
            if singularity_no_mount:
                for part in singularity_no_mount.split(","):
                    part = part.strip()
                    if part:
                        no_mount_args.extend(["--no-mount", part])
            # [CUSTOM] Fresh host-side scratch for /tmp and $HOME (see singularity_scratch_dir in
            # the class docstring). Recreated on every attempt so a retry never sees what a
            # failed attempt wrote. Inside the container $HOME is the user's passwd home
            # (/root under --fakeroot); --scratch puts an empty directory over that path, the
            # host home itself is never mounted.
            self._remove_scratch_dir()
            self._scratch_dir = Path(tempfile.mkdtemp(prefix="singularity_scratch_", dir=self._scratch_base))
            container_home = "/root" if self._fakeroot else pwd.getpwuid(os.getuid()).pw_dir
            scratch_args = ["-W", str(self._scratch_dir), "--scratch", "/tmp", "--scratch", container_home]
            # Use exec + wrapper so /app exists before runtime chdir to image WORKDIR (R2E-Gym has no /app)
            bootstrap_cmd = [
                "bash",
                "-c",
                'exec /staging/bootstrap.sh "$@"',
                "bash",
                self._workdir,
                "/staging/_hbexec.py",
                "--port",
                str(self._server_port),
                "--workdir",
                self._workdir,
            ]
            cmd = [
                "singularity",
                "exec",
                *no_mount_args,
                "--pwd",
                self._workdir,
                "--writable-tmpfs",
                *(["--fakeroot"] if self._fakeroot else []),
                "--containall",
                "--pid",
                *scratch_args,
                *bind_mounts,
                str(self._sif_path),
                *bootstrap_cmd,
            ]

            self.logger.info(
                f"Starting Singularity container with server on port {self._server_port} (attempt {port_attempt + 1}/{max_port_retries})"
            )

            # Release the reserved port and immediately start the container
            # The small window here is unavoidable, but SO_REUSEADDR helps
            reserved_socket.close()

            # [CUSTOM] New session: the container must not share the host process group. Otherwise
            # task code calling killpg() on its own group (e.g. a test script whose child
            # was started without setsid) SIGKILLs ng_run and every Gym server with it.
            self._server_process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
            )

            # Start background task to stream server output
            self._stream_task = asyncio.create_task(self._stream_server_output())

            # Wait for server to be ready
            self._http_client = httpx.AsyncClient(timeout=30.0)
            server_ready = False

            for i in range(60):  # 60 second timeout for server startup
                try:
                    response = await self._http_client.get(f"http://localhost:{self._server_port}/health")
                    if response.status_code == 200:
                        # IMPORTANT: Verify OUR server is still alive before declaring ready.
                        # Another concurrent trial may have grabbed this port and responded
                        # to our health check (Singularity shares host network namespace).
                        if self._server_process.returncode is not None:
                            await self._stream_task
                            last_error = RuntimeError(
                                f"Port collision on {self._server_port}: health check succeeded "
                                f"but our server process died. Another trial grabbed this port."
                            )
                            self.logger.warning(
                                f"Health check succeeded but server process died - "
                                f"port {self._server_port} collision with another trial"
                            )
                            break  # Will trigger retry with new port
                        self.logger.info("Singularity FastAPI server is ready")
                        # Start memory watchdog now that server is ready
                        self._protected_pids = _process_tree(self._server_process.pid)
                        self._memory_watchdog_task = asyncio.create_task(self._memory_watchdog())
                        server_ready = True
                        break
                except httpx.RequestError:
                    pass

                # Check if process died (possibly due to port conflict)
                if self._server_process.returncode is not None:
                    await self._stream_task
                    last_error = RuntimeError(
                        f"Server process died on port {self._server_port}. Check trial.log for server output."
                    )
                    self.logger.warning(
                        f"Server failed to start on port {self._server_port}, will retry with new port"
                    )
                    break

                await asyncio.sleep(1)

            if server_ready:
                return

            # Clean up failed attempt before retry
            if self._http_client:
                await self._http_client.aclose()
                self._http_client = None

        # All retries exhausted
        raise last_error or RuntimeError(
            f"Failed to start Singularity FastAPI server after {max_port_retries} port attempts"
        )

    def _remove_scratch_dir(self) -> None:
        """[CUSTOM] Delete this container's scratch directory (its /tmp and $HOME)."""
        if self._scratch_dir is not None:
            shutil.rmtree(self._scratch_dir, ignore_errors=True)
            self._scratch_dir = None

    async def _stream_server_output(self) -> None:
        """Stream server stdout/stderr to logger in real-time."""
        if not self._server_process or not self._server_process.stdout:
            return

        try:
            async for line in self._server_process.stdout:
                decoded = line.decode(errors="replace").rstrip()
                if decoded:
                    # Log at debug level to avoid cluttering trial logs
                    self.logger.debug(f"[server] {decoded}")
        except Exception as e:
            self.logger.debug(f"Server output stream ended: {e}")

    def _get_process_tree_memory(self, pid: int) -> int:
        """Total PSS (RSS fallback) of a process and all its descendants, in bytes; 0 on error."""
        try:
            return sum(_process_memory(p) for p in _process_tree(pid))
        except Exception:
            return 0

    def _kill_largest_processes(self, excess_bytes: int) -> tuple[list[tuple[int, str, int]], int]:
        """[CUSTOM] OOM-killer semantics: SIGKILL the largest unprotected processes until excess_bytes are freed.

        Mirrors what the kernel does in a Docker cgroup at the task's memory limit (harbor's
        Docker environment sets deploy.resources.limits.memory): processes die largest first,
        the container, the exec server and the agent's tmux session survive, and the agent
        sees "Killed" in its terminal instead of losing the whole trial.

        Returns:
            (pid, cmdline, MB) of each killed process, and the bytes they held.
        """
        candidates = sorted(
            ((_process_memory(p), p) for p in _process_tree(self._server_process.pid) - self._protected_pids),
            reverse=True,
        )
        killed, freed = [], 0
        for mem, pid in candidates:
            if freed >= excess_bytes or mem == 0:
                break
            cmdline = _process_cmdline(pid)
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                continue
            killed.append((pid, cmdline, mem // 1024 // 1024))
            freed += mem
        return killed, freed

    async def _memory_watchdog(self) -> None:
        """Monitor memory usage and enforce the task's memory limit.

        This runs as a background task while the container is active.
        Features:
        - Checks every 1s ([CUSTOM] was 3s below 50% usage)
        - Explosion detection: warns if memory growth rate would hit limit in <5s
        - Kill threshold at 95%: leaves headroom before actual OOM
        - [CUSTOM] Over the threshold, kills the largest unprotected processes (see
          _kill_largest_processes), as the kernel OOM killer does in harbor's Docker
          environment; kills the whole container only when that cannot bring usage under
          the threshold, or after max_kill_rounds rounds in one trial
        """
        # Configuration
        base_interval = 1  # seconds - normal check interval ([CUSTOM] was 3: a fast hog overshot the limit 3x)
        fast_interval = 1  # seconds - when memory is high
        warning_threshold = 0.5  # Switch to fast mode at 50%
        kill_threshold = 0.95  # Kill at 95% to leave headroom
        max_kill_rounds = 50  # process-kill rounds per trial before killing the container

        # State tracking
        last_mem_usage = 0
        last_check_time = 0.0
        kill_rounds = 0

        self.logger.debug(
            f"Memory watchdog started: limit={self._memory_limit_bytes // 1024 // 1024}MB, "
            f"kill_at={kill_threshold * 100:.0f}%, intervals={fast_interval}s/{base_interval}s"
        )

        while True:
            try:
                # Check if server is still running
                if not self._server_process or self._server_process.returncode is not None:
                    self.logger.debug("Memory watchdog: server process ended, stopping watchdog")
                    break

                # Get memory usage of the entire process tree
                current_time = asyncio.get_event_loop().time()
                mem_usage = self._get_process_tree_memory(self._server_process.pid)
                mem_mb = mem_usage / 1024 / 1024
                limit_mb = self._memory_limit_bytes / 1024 / 1024
                usage_pct = mem_usage / self._memory_limit_bytes if self._memory_limit_bytes > 0 else 0

                # Calculate growth rate (bytes per second)
                if last_check_time > 0 and last_mem_usage > 0:
                    time_delta = current_time - last_check_time
                    if time_delta > 0:
                        growth_rate = (mem_usage - last_mem_usage) / time_delta
                        # Warn if growth rate would hit limit in less than 5 seconds
                        if growth_rate > 0:
                            remaining_bytes = self._memory_limit_bytes * kill_threshold - mem_usage
                            time_to_limit = remaining_bytes / growth_rate if growth_rate > 0 else float("inf")
                            if time_to_limit < 5 and time_to_limit > 0:
                                self.logger.warning(
                                    f"Memory explosion detected: {mem_mb:.0f}MB, "
                                    f"growing {growth_rate / 1024 / 1024:.0f}MB/s, "
                                    f"~{time_to_limit:.1f}s until limit"
                                )

                last_mem_usage = mem_usage
                last_check_time = current_time

                # Over the threshold (95% to leave some headroom): kill the largest processes
                # until back under it, as the kernel OOM killer would. Kill the whole container
                # only when that is impossible (the protected processes alone are over the
                # limit, or nothing could be killed) or after max_kill_rounds rounds.
                threshold_bytes = self._memory_limit_bytes * kill_threshold
                if mem_usage > threshold_bytes:
                    victims, freed = [], 0
                    if kill_rounds < max_kill_rounds:
                        victims, freed = self._kill_largest_processes(int(mem_usage - threshold_bytes))
                    self._memory_kills.extend(victims)
                    if victims and mem_usage - freed <= threshold_bytes:
                        kill_rounds += 1
                        self.logger.warning(
                            f"Memory limit exceeded: {mem_mb:.0f}MB > {limit_mb * kill_threshold:.0f}MB "
                            f"({usage_pct * 100:.0f}%). Killed {len(victims)} process(es), largest first: "
                            + "; ".join(f"pid {pid} {mb}MB {cmd[:100]}" for pid, cmd, mb in victims)
                        )
                        last_mem_usage = 0  # the next reading is after the kill: no growth rate
                        await asyncio.sleep(fast_interval)
                        continue
                    error_msg = f"Container exceeded memory limit ({mem_mb:.0f}MB > {limit_mb * kill_threshold:.0f}MB)"
                    self.logger.error(
                        f"Memory limit exceeded: {mem_mb:.0f}MB > {limit_mb * kill_threshold:.0f}MB ({usage_pct * 100:.0f}%); "
                        f"killing processes cannot bring it under the limit (round {kill_rounds}, "
                        f"{len(victims)} killed). Killing container to prevent OOM."
                    )
                    # Set flag BEFORE killing so exec() can check it
                    self._memory_limit_exceeded = error_msg
                    # Kill the Singularity process - it will clean up internal processes
                    self._server_process.kill()
                    # Don't raise here - let exec() detect the error and raise properly
                    return

                # Adaptive interval: fast when memory is high
                if usage_pct > warning_threshold:
                    interval = fast_interval
                else:
                    interval = base_interval

                await asyncio.sleep(interval)

            except asyncio.CancelledError:
                self.logger.debug("Memory watchdog cancelled")
                raise
            except Exception as e:
                self.logger.debug(f"Memory watchdog error (continuing): {e}")
                await asyncio.sleep(base_interval)  # Sleep to prevent busy-loop on errors

    async def start(self, force_build: bool) -> None:
        """Start the Singularity environment."""
        if self._is_sif_image:
            self._sif_path = Path(self.task_env_config.docker_image)
        else:
            self._sif_path = await self._convert_docker_to_sif(self.task_env_config.docker_image)

        # Start the FastAPI server
        await self._start_server()

    async def stop(self, delete: bool) -> None:
        """Stop the Singularity environment and all child processes."""
        # Close HTTP client (don't send /shutdown - it could hit another trial's server
        # if there was a port collision; just terminate our process directly)
        if self._http_client:
            await self._http_client.aclose()
            self._http_client = None

        # Cancel memory watchdog first
        if self._memory_watchdog_task and not self._memory_watchdog_task.done():
            self._memory_watchdog_task.cancel()
            try:
                await self._memory_watchdog_task
            except asyncio.CancelledError:
                pass

        # Terminate server process and its children
        # Singularity with --containall should propagate signals to internal processes
        if self._server_process and self._server_process.returncode is None:
            pid = self._server_process.pid

            # First, try graceful termination
            # Singularity should propagate SIGTERM to container processes
            self._server_process.terminate()
            self.logger.debug(f"Sent SIGTERM to Singularity process {pid}")

            # Wait for graceful shutdown
            try:
                await asyncio.wait_for(self._server_process.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                # Force kill
                self.logger.debug("Graceful shutdown timed out, force killing")
                self._server_process.kill()
                await self._server_process.wait()

            # Run pkill as a backup to catch any escaped child processes
            # (e.g., processes that daemonized or detached)
            try:
                subprocess.run(["pkill", "-9", "-P", str(pid)], capture_output=True, timeout=5)
            except Exception:
                pass

        # Cancel stream task if running
        if hasattr(self, "_stream_task") and self._stream_task:
            self._stream_task.cancel()
            try:
                await self._stream_task
            except asyncio.CancelledError:
                pass

        # Cleanup staging directory
        if self._staging_dir and self._staging_dir.exists():
            shutil.rmtree(self._staging_dir, ignore_errors=True)
        self._remove_scratch_dir()

        # [CUSTOM] Per-trial environment metrics for harbor_agent/app.py. Written here because
        # harbor calls stop() after the verifier, so kills in both phases count, and into the
        # trial dir itself, which is not mounted in the container (the agent cannot edit it).
        try:
            (self.trial_paths.trial_dir / ENVIRONMENT_METRICS_FILENAME).write_text(
                json.dumps({"memory_process_kills": len(self._memory_kills)})
            )
        except OSError as e:
            self.logger.warning(f"Could not write {ENVIRONMENT_METRICS_FILENAME}: {e}")

        # Note: We don't delete .sif files as they can be reused
        if delete:
            self.logger.debug(f"Singularity image preserved at {self._sif_path} for reuse")

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
    ) -> ExecResult:
        """Execute a command in the Singularity container via HTTP."""
        if not self._http_client or not self._server_port:
            raise RuntimeError("Singularity environment not started")

        # Check if memory watchdog already killed the container
        if self._memory_limit_exceeded:
            raise MemoryLimitExceededError(self._memory_limit_exceeded)

        try:
            # Calculate HTTP timeout:
            # - If timeout_sec provided: add 10s buffer for HTTP overhead
            # - If timeout_sec is None: use a generous default (600s) to prevent
            #   infinite hangs when the container dies (e.g. OOM-killed).
            _DEFAULT_HTTP_TIMEOUT = 600
            http_timeout = (timeout_sec + 10) if timeout_sec else _DEFAULT_HTTP_TIMEOUT

            response = await self._http_client.post(
                f"http://localhost:{self._server_port}/exec",
                json={
                    "command": command,
                    "cwd": cwd,
                    "env": env,
                    "timeout_sec": timeout_sec,
                },
                timeout=http_timeout,
            )
            response.raise_for_status()
            result = response.json()

            exec_result = ExecResult(
                stdout=result.get("stdout"),
                stderr=result.get("stderr"),
                return_code=result.get("return_code", 1),
            )

            # Log errors so they're visible in trial logs (stderr is otherwise discarded)
            if exec_result.return_code != 0:
                error_output = exec_result.stderr or exec_result.stdout or "<no output>"
                self.logger.warning(f"Command failed (rc={exec_result.return_code}): {error_output}")

            return exec_result

        except httpx.TimeoutException:
            # Check if memory watchdog killed the container during request
            if self._memory_limit_exceeded:
                raise MemoryLimitExceededError(self._memory_limit_exceeded)
            raise asyncio.TimeoutError(
                f"HTTP request timed out after {http_timeout} seconds" if http_timeout else "HTTP request timed out"
            )
        except (httpx.ConnectError, httpx.RemoteProtocolError):
            # Check if memory watchdog killed the container
            if self._memory_limit_exceeded:
                raise MemoryLimitExceededError(self._memory_limit_exceeded)
            raise  # Re-raise original error if not memory-related

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        """Upload a file to the container via staging directory."""
        source = Path(source_path)
        if not source.exists():
            raise FileNotFoundError(f"Source file not found: {source}")

        # Copy to staging
        staging_file = self._staging_dir / source.name
        shutil.copy2(source, staging_file)

        # Move to target in container
        result = await self.exec(f"cp /staging/{source.name} {target_path}")
        if result.return_code != 0:
            error_output = result.stderr or result.stdout or "<no output>"
            raise RuntimeError(f"Failed to upload file: {error_output}")

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        """Upload a directory to the container via staging directory."""
        source = Path(source_dir)
        if not source.exists():
            raise FileNotFoundError(f"Source directory not found: {source}")

        # Copy to staging
        staging_subdir = self._staging_dir / source.name
        if staging_subdir.exists():
            shutil.rmtree(staging_subdir)
        shutil.copytree(source, staging_subdir)

        # [CUSTOM] Harbor's Verifier uploads the task tests to /tests right before running
        # tests/test.sh, in the same container the agent used: see _prepare_verifier_upload.
        if target_dir.rstrip("/") == str(EnvironmentPaths.tests_dir):
            await self._prepare_verifier_upload(staging_subdir)

        # Create target directory and copy
        await self.exec(f"mkdir -p {target_dir}")
        result = await self.exec(f"cp -r /staging/{source.name}/* {target_dir}/")
        if result.return_code != 0:
            # Try alternative approach
            result = await self.exec(f"cp -r /staging/{source.name} {target_dir}")
            if result.return_code != 0:
                error_output = result.stderr or result.stdout or "<no output>"
                raise RuntimeError(f"Failed to upload directory: {error_output}")

    async def _prepare_verifier_upload(self, staged_tests: Path) -> None:
        """[CUSTOM] Keep files the agent wrote from deciding the verifier's result.

        The agent can write anywhere the verifier later reads:
        - / is writable in the overlay: it can create /tests (e.g. a conftest.py), or a
          /pytest.ini, which pytest finds because it looks for its configuration in /tests
          and the directories above it. With one, / becomes the rootdir and a /conftest.py
          is loaded too (with pytest < 8, even without a configuration file);
        - /app is the cwd of test.sh: `python3 -m pytest` puts it first on sys.path, so an
          agent's inspect.py or pytest.py replaces the real module;
        - its $HOME is the verifier's too: test.sh pip-installs into ~/.local (the image's
          site-packages are not writable without --fakeroot), and Python puts that user site
          before the image's packages and runs its usercustomize.py and .pth files, so a fake
          pytest, a pytest plugin or startup code planted there would decide the result;
        - /logs/verifier is a host directory: a reward file left there counts if test.sh
          exits before writing its own.
        Before the tests are copied in:
        - remove /tests, which the task images do not ship (verification fails if it cannot);
        - remove reward and report files from the verifier directory;
        - replace a known test.sh with a hardened copy (_harden_verifier_tests).
        The agent's code and the packages it installed stay importable by the tests.

        A process the agent left running can still act during verification (e.g. recreate
        files after these checks): only killing the agent's processes would stop it.
        """
        # The agent runs as the same user, so it can make rm fail: with `chmod 555 /tests`, a
        # planted conftest.py stays while cp still overwrites the test files it pre-created.
        # Permissions are restored first, and a /tests that is still there aborts verification.
        tests_dir = EnvironmentPaths.tests_dir
        result = await self.exec(
            f"chmod -R u+rwX {tests_dir} 2>/dev/null; rm -rf {tests_dir} && test ! -e {tests_dir}"
        )
        if result.return_code != 0:
            error_output = result.stderr or result.stdout or "<no output>"
            raise RuntimeError(f"Could not clear {tests_dir} before verification: {error_output}")
        for path in (
            self.trial_paths.reward_text_path,
            self.trial_paths.reward_json_path,
            self.trial_paths.verifier_dir / "ctrf.json",
        ):
            path.unlink(missing_ok=True)
        self._harden_verifier_tests(staged_tests)

    def _harden_verifier_tests(self, staged_tests: Path) -> None:
        """[CUSTOM] Replace the staged copy of a known test.sh with _HARDENED_TEST_RUNNER.

        Same steps, output and reward as the original, but:
        - pip runs with a new empty $HOME, so the agent's ~/.local and pip configuration play
          no part in installing pytest and the test requirements;
        - pytest runs under `python3 -P -s`: the cwd /app and the agent's user site are
          appended at the end of sys.path (still importable, but they cannot shadow the
          stdlib, pytest or the image's packages) and the user site's usercustomize.py and
          .pth files do not run;
        - only pytest plugins installed outside the agent's user site are loaded;
        - `-c /dev/null --rootdir=/tests --confcutdir=/tests`: no pytest.ini or conftest.py
          above /tests.
        Only a test.sh whose SHA-256 is in _KNOWN_TEST_RUNNERS_SHA256 is replaced; any other
        runs unchanged, with a warning. The task store is never modified.

        It relies on the agent not being able to write the image's files, true only without
        --fakeroot (singularity_fakeroot: false): the image is root-owned and the agent runs
        as the host uid. Under --fakeroot the agent is root in the container and can replace
        the image's pytest, plugins or site-packages, which this does not protect against.
        """
        test_sh = staged_tests / "test.sh"
        if not test_sh.exists():
            return
        content = test_sh.read_bytes()
        if hashlib.sha256(content).hexdigest() not in _KNOWN_TEST_RUNNERS_SHA256:
            self.logger.warning(f"{test_sh.name} is not a known test runner: running it unchanged (not hardened)")
            return
        if self._fakeroot:
            self.logger.warning(
                "singularity_fakeroot is on: the agent can write the image's site-packages, "
                "so the hardened test runner does not keep it from replacing pytest"
            )
        test_sh.write_text(_HARDENED_TEST_RUNNER)

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        """Download a file from the container via staging directory."""
        target = Path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)

        # Copy to staging in container
        filename = Path(source_path).name
        staging_path = f"/staging/download_{filename}"
        result = await self.exec(f"cp {source_path} {staging_path}")
        if result.return_code != 0:
            error_output = result.stderr or result.stdout or "<no output>"
            raise RuntimeError(f"Failed to download file: {error_output}")

        # Copy from staging to target
        staging_file = self._staging_dir / f"download_{filename}"
        if staging_file.exists():
            shutil.copy2(staging_file, target)
            staging_file.unlink()
        else:
            raise RuntimeError(f"File not found in staging: {staging_file}")

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        """Download a directory from the container via staging directory."""
        target = Path(target_dir)
        target.mkdir(parents=True, exist_ok=True)

        # Copy to staging in container
        dirname = Path(source_dir).name
        staging_path = f"/staging/download_{dirname}"
        result = await self.exec(f"cp -r {source_dir} {staging_path}")
        if result.return_code != 0:
            error_output = result.stderr or result.stdout or "<no output>"
            raise RuntimeError(f"Failed to download directory: {error_output}")

        # Copy from staging to target
        staging_subdir = self._staging_dir / f"download_{dirname}"
        if staging_subdir.exists():
            # Copy contents
            for item in staging_subdir.iterdir():
                dest = target / item.name
                if item.is_dir():
                    if dest.exists():
                        shutil.rmtree(dest)
                    shutil.copytree(item, dest)
                else:
                    shutil.copy2(item, dest)
            shutil.rmtree(staging_subdir)
        else:
            raise RuntimeError(f"Directory not found in staging: {staging_subdir}")

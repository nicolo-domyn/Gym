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
import asyncio
import json
import os
import pwd
import re
import socket
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from harbor.agents.terminus_2.terminus_2 import Terminus2, Terminus2Options
from harbor.agents.terminus_2.tmux_session import TmuxSession
from harbor.environments.base import BaseEnvironment
from harbor.llms.base import BaseLLM, ContextLengthExceededError, LLMBackend
from harbor.models.agent.context import AgentContext
from harbor.models.trial.paths import EnvironmentPaths
from pydantic import Field
from tenacity import RetryCallState

from responses_api_agents.harbor_agent.custom_agents.llms.nemo_gym_llm import NemoGymLLM
from responses_api_agents.harbor_agent.custom_envs.singularity.singularity import (
    _CONTAINER_HOSTNAME,
    _CONTAINER_USER,
    MemoryLimitExceededError,
)


def host_path_prefixes(mountinfo: str, users: Iterable[str | None]) -> dict[str, str]:
    """[CUSTOM] Host path prefixes in a container's mount table that name a cluster user.

    The container's /proc/self/mountinfo lists the host side of each bind (the path within its
    filesystem, e.g. /fast/<project>/<user>/harbor_scratch/... for a Lustre bind), and findmnt
    shows the same paths. For every path in the table with one of the user names as a
    component, the prefix up to the first such component maps to the same prefix with
    _CONTAINER_USER. The first component is never taken: with a user name like `app`, /app
    would be rewritten.

    Args:
        mountinfo: The container's /proc/self/mountinfo.
        users: The cluster user names to hide (None, root and _CONTAINER_USER are skipped).

    Returns:
        Prefix -> replacement.
    """
    names = {u for u in users if u and u not in ("root", _CONTAINER_USER)}
    prefixes: dict[str, str] = {}
    for field in mountinfo.split():
        # mountinfo escapes spaces and the like as octal (\040); findmnt shows them decoded.
        decoded = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), field)
        for path in {field, decoded}:
            parts = path.split("/")
            i = next((i for i in range(2, len(parts)) if parts[i] in names), None)
            if parts[0] == "" and i is not None:
                prefixes["/".join(parts[: i + 1])] = "/".join([*parts[:i], _CONTAINER_USER])
    return prefixes


def redact_identity(text: str, host_prefixes: Mapping[str, str], hostname: str | None) -> str:
    """[CUSTOM] Replace host paths naming the cluster user, and the node name, in terminal text.

    The container shows `user` and `sandbox` (see singularity.py: _passwd_file, _identity_args),
    but the mount table (/proc/self/mountinfo, findmnt) lists the host side of each bind, whose
    path holds the cluster user name (e.g. /fast/<project>/<user>/harbor_scratch/...). Only
    those exact prefixes are replaced (see host_path_prefixes), not the bare user name, which
    can be a common word (`app`, `data`) and would rewrite paths and file contents. The host
    paths are unreachable from the container, so renaming them breaks nothing the model could
    use.

    Args:
        text: Terminal text (a captured pane).
        host_prefixes: Host path prefix -> replacement (host_path_prefixes).
        hostname: The node's host name, or None to leave host names alone.

    Returns:
        The text with each prefix (followed by `/` or the end of the path) and each whole-word
        occurrence of the host name replaced.
    """
    if not text:
        return text
    # Longest first, so a longer prefix is replaced before one it contains.
    for prefix in sorted(host_prefixes, key=len, reverse=True):
        text = re.sub(rf"{re.escape(prefix)}(?![\w.-])", lambda _m, r=host_prefixes[prefix]: r, text)
    hosts = set()
    if hostname and hostname not in ("localhost", _CONTAINER_HOSTNAME):
        hosts = {hostname, hostname.split(".")[0]}
    for host in sorted(hosts, key=len, reverse=True):
        text = re.sub(rf"(?<![\w-]){re.escape(host)}(?![\w-])", _CONTAINER_HOSTNAME, text)
    return text


def _owner(path: Path) -> str | None:
    """[CUSTOM] The name of the user owning path, or None if it is missing or has no name."""
    try:
        return Path(path).owner()
    except (OSError, KeyError):
        return None


class _RedactingTmuxSession(TmuxSession):
    """[CUSTOM] TmuxSession whose captured panes go through redact_identity.

    All terminal text Terminus2 shows the model comes from capture_pane. The containers run on
    this node as this user, so this process's user and host names are the ones to hide, and
    so is the owner of the task's directory (its files are bound at /staging/env_files from a
    task store that can belong to a colleague). The host paths to hide are read once from the
    container's own mount table, at the first capture (the container is running by then):
    exactly what the model could see.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._redact_user = pwd.getpwuid(os.getuid()).pw_name
        self._redact_hostname = socket.gethostname()
        self._redact_prefixes: dict[str, str] | None = None

    async def _host_path_prefixes(self) -> dict[str, str]:
        """The container's host path prefixes (host_path_prefixes), read on the first call.

        If the mount table cannot be read, nothing is cached and the next capture tries again.
        """
        if self._redact_prefixes is None:
            result = await self.environment.exec("cat /proc/self/mountinfo")
            if result.return_code != 0:
                return {}
            users = (self._redact_user, _owner(self.environment.environment_dir))
            self._redact_prefixes = host_path_prefixes(result.stdout or "", users)
        return self._redact_prefixes

    async def capture_pane(self, capture_entire: bool = False) -> str:
        return redact_identity(
            await super().capture_pane(capture_entire=capture_entire),
            await self._host_path_prefixes(),
            self._redact_hostname,
        )


def _retry_query_llm(retry_state: RetryCallState) -> bool:
    """[CUSTOM-CONTEXT-FULL] Whether Terminus2NemoGym._query_llm retries a failed call.

    Every Exception, except ContextLengthExceededError with summarization off: _query_llm
    then re-raises it, and a retry would send the same prompt, generating up to the rest of
    the context again for nothing. Terminus2's own retry (harbor v0.24.0) now skips every
    ContextLengthExceededError, which with summarization on _query_llm handles itself, so the
    two agree; this one keeps the rule independent of the parent's.
    """
    error = retry_state.outcome.exception() if retry_state.outcome is not None else None
    if not isinstance(error, Exception):
        return False
    agent = retry_state.args[0]
    return not (isinstance(error, ContextLengthExceededError) and not agent.options.enable_summarize)


class Terminus2NemoGymOptions(Terminus2Options):
    """[CUSTOM] Terminus2's options plus the ones Terminus2NemoGym reads itself.

    Harbor (v0.24.0) checks an agent's kwargs against its options_model and rejects unknown
    ones, in Job.create (AgentFactory.run_preflight) and again in BaseAgent.__init__.
    """

    responses_create_params: dict[str, Any] | None = Field(
        default=None,
        description="Gym responses_create_params, sent as chat-completions parameters (NemoGymLLM).",
    )
    nemo_model_server_timeout_sec: float = Field(
        default=120.0,
        description="Timeout in seconds of each request to the NeMo Gym model server.",
    )


class Terminus2NemoGym(Terminus2):
    """Terminus2 variant that uses a NeMo Gym model server-compatible BaseLLM."""

    options_model = Terminus2NemoGymOptions
    options: Terminus2NemoGymOptions

    # [CUSTOM-CONTEXT-FULL] Terminus2._query_llm (harbor v0.24.0) with _retry_query_llm.
    _query_llm = Terminus2._query_llm.retry_with(retry=_retry_query_llm)

    @staticmethod
    def name() -> str:
        return "terminus-2-nemo-gym"

    def _init_llm(
        self,
        llm_backend: LLMBackend | str,
        model_name: str,
        temperature: float | None,
        collect_rollout_details: bool,
        llm_kwargs: dict[str, Any] | None,
        api_base: str | None,
        session_id: str | None,
        max_thinking_tokens: int | None,
        reasoning_effort: str | None,
        model_info: dict[str, Any] | None,
        use_responses_api: bool,
    ) -> BaseLLM:
        """[CUSTOM] A NemoGymLLM in place of the LiteLLM or Tinker backend of Terminus2.

        Terminus2.__init__ (harbor v0.24.0) builds its LLM through this method; it no longer
        takes a ready `llm`. Sampling parameters come from responses_create_params, so the
        LiteLLM-only arguments (llm_backend, temperature, llm_kwargs, session_id,
        max_thinking_tokens, reasoning_effort, use_responses_api) are unused, as they were
        when this agent passed its NemoGymLLM as `llm`.
        """
        if api_base is None:
            raise ValueError("api_base is required for Terminus2NemoGym")
        return NemoGymLLM(
            model_name=model_name,
            api_base=api_base,
            collect_rollout_details=collect_rollout_details,
            model_info=model_info,
            responses_create_params=self.options.responses_create_params,
            timeout_sec=self.options.nemo_model_server_timeout_sec,
            # [CUSTOM] The agent's logger, a child of the per-trial logger that trial.py passes
            # to the agent (job.log FileHandler, DEBUG level): NemoGymLLM's own diagnostic
            # logging lands in the same job.log.
            logger=self.logger,
        )

    async def setup(self, environment: BaseEnvironment) -> None:
        """[CUSTOM] Terminus2.setup (harbor v0.24.0) with a _RedactingTmuxSession.

        Same steps as the parent otherwise; a test fails if a harbor bump changes them.
        """
        if self.options.record_terminal_session:
            local_recording_path = environment.trial_paths.agent_dir / "recording.cast"
            remote_recording_path = EnvironmentPaths.agent_dir / "recording.cast"
        else:
            local_recording_path = None
            remote_recording_path = None

        self._session = _RedactingTmuxSession(
            session_name=self.name(),
            environment=environment,
            logging_path=EnvironmentPaths.agent_dir / "terminus_2.pane",
            local_asciinema_recording_path=local_recording_path,
            remote_asciinema_recording_path=remote_recording_path,
            pane_width=self.options.tmux_pane_width,
            pane_height=self.options.tmux_pane_height,
            extra_env=self._extra_env,
            user=environment.default_user,
        )
        await self._session.start()

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        """Override run() to gracefully handle agent errors.

        The parent's run() has a finally block that saves rollout_details and
        dumps the trajectory before any exception propagates. By catching
        exceptions here, we let Harbor's trial system proceed normally with the
        verifier — returning the agent's conversation history from all completed
        turns (reward will be 0 for incomplete work) instead of crashing the
        entire rollout batch.
        """
        self._memory_limit_exceeded = False
        run_start = time.monotonic()
        try:
            await super().run(instruction, environment, context)
        except MemoryLimitExceededError as e:
            self._memory_limit_exceeded = True
            self.logger.info(f"Agent error: {type(e).__name__}: {e}. Returning history from completed turns.")
        except asyncio.CancelledError:
            # [CUSTOM] Log the live counters here, at the exact moment of cancellation.
            # Must re-raise not to break asyncio's cancellation contract.
            elapsed = time.monotonic() - run_start
            self.logger.info(
                f"[terminus_2_nemo_gym] Agent cancelled after {elapsed:.1f}s wall-clock, "
                f"n_episodes={self._n_episodes}, n_llm_calls={len(self._api_request_times)}, "
                f"last_call_durations_msec={self._api_request_times[-3:]}"
            )
            raise
        except Exception as e:
            self.logger.info(f"Agent error: {type(e).__name__}: {e}. Returning history from completed turns.")
        finally:
            # [CUSTOM] Work around laude-institute/harbor bug, fixed upstream in PR #686
            # (laude-institute/harbor@8c040e1b, 2026-02-13), absent from our former pin
            # (9dddd797b, 2026-01-27). harbor v0.24.0 includes the fix, so this is now a no-op.
            #
            # The bug: Terminus2.run()'s own finally block reports n_episodes from a local
            # `actual_episodes` var that only gets assigned if _run_agent_loop() returns
            # normally. On ANY exception out of the loop -- including the
            # AgentTimeoutError/CancelledError case above -- it silently stays at its
            # pre-loop default of 0, even if many episodes actually completed.
            # self._n_episodes is updated live inside the loop
            # (`self._n_episodes = episode + 1` after each turn) and is always correct;
            # overwriting with it here is a no-op in the non-buggy case.
            if context.metadata is not None:
                context.metadata["n_episodes"] = self._n_episodes
            self._attach_routed_experts_to_trajectory()
            self._write_agent_error_flags()
            # [UPSTREAM-FIX nemo-nemo/Gym#1669, a7c4c7bf3] Close the LLM's persistent HTTP
            # client now the episode is done.
            llm = getattr(self, "_llm", None)
            if isinstance(llm, NemoGymLLM):
                try:
                    await llm.aclose()
                except Exception:
                    pass  # teardown is best-effort; never fail the trial on cleanup

    def _attach_routed_experts_to_trajectory(self) -> None:
        """Add NeMo Gym routed experts to Harbor metrics.extra before Gym converts the trajectory."""
        llm = getattr(self, "_llm", None)
        if not isinstance(llm, NemoGymLLM):
            return

        modified = False
        for step in getattr(self, "_trajectory_steps", []):
            if getattr(step, "source", None) != "agent":
                continue
            metrics = getattr(step, "metrics", None)
            if metrics is None:
                continue

            routed_experts = llm.pop_routed_experts_for_rollout_details(
                getattr(metrics, "prompt_token_ids", None),
                getattr(metrics, "completion_token_ids", None),
                getattr(metrics, "logprobs", None),
            )
            if routed_experts is None:
                continue
            metrics_extra = metrics.extra or {}
            metrics_extra["routed_experts"] = routed_experts
            metrics.extra = metrics_extra
            modified = True

        if modified:
            self._dump_trajectory()

    def _write_agent_error_flags(self) -> None:
        """Write agent error flags to disk for app.py to pick up."""
        try:
            flags: dict[str, bool] = {
                "memory_limit_exceeded": self._memory_limit_exceeded,
            }
            llm = getattr(self, "_llm", None)
            if llm and isinstance(llm, NemoGymLLM):
                flags["context_length_exceeded"] = llm.context_length_exceeded
            (self.logs_dir / "agent_error_flags.json").write_text(json.dumps(flags))
        except Exception:
            pass  # Don't let flag-writing failures break the agent

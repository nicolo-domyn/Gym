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
import getpass
import json
import re
import socket
import time
from pathlib import Path
from typing import Any, Literal

from harbor.agents.terminus_2.terminus_2 import Terminus2
from harbor.agents.terminus_2.tmux_session import TmuxSession
from harbor.environments.base import BaseEnvironment
from harbor.llms.base import BaseLLM
from harbor.models.agent.context import AgentContext
from harbor.models.trial.paths import EnvironmentPaths

from responses_api_agents.harbor_agent.custom_agents.llms.nemo_gym_llm import NemoGymLLM
from responses_api_agents.harbor_agent.custom_envs.singularity.singularity import MemoryLimitExceededError


# [CUSTOM-HARBOR-REDACT-IDENTITY 2026-12-10] What the cluster user name and node host name
# are shown as in the terminal screens the model reads.
REDACTED_USER = "agent"
REDACTED_HOST = "sandbox"


def redact_identity(text: str, user: str | None, hostname: str | None) -> str:
    """Replace the cluster user and node names in terminal text with neutral ones.

    [CUSTOM-HARBOR-REDACT-IDENTITY 2026-12-10] Without --fakeroot the container runs as the
    real cluster user on the node's own UTS namespace, so the shell prompt in every screen
    the model reads was e.g. `jdoe@lrdn0001:/app$`, and the same names showed up in
    `ls -l` owners and home-directory paths. That puts a real person's user name and the
    node name into the training data. Both names become fixed placeholders
    (`agent@sandbox:/app$`). The user name is left alone when it is root (the --fakeroot
    case), which identifies nobody.

    Args:
        text: Terminal text (a captured pane).
        user: The user name inside the container, or None if unknown.
        hostname: The host name inside the container, or None if unknown.

    Returns:
        The text with each whole-word occurrence of the names replaced.
    """
    if not text:
        return text
    hosts = set()
    if hostname and hostname != "localhost":
        hosts = {hostname, hostname.split(".")[0]}
    # Longest first, so the full name is replaced before its first label.
    for host in sorted(hosts, key=len, reverse=True):
        text = re.sub(rf"(?<![\w-]){re.escape(host)}(?![\w-])", REDACTED_HOST, text)
    if user and user != "root":
        text = re.sub(rf"(?<![\w.-]){re.escape(user)}(?![\w-])", REDACTED_USER, text)
    return text


class _RedactingTmuxSession(TmuxSession):
    """TmuxSession whose captured panes go through redact_identity.

    Every terminal screen or incremental output Terminus2 shows the model comes from
    capture_pane (get_incremental_output, the summarization prompts, the episode-0 state).
    """

    def __init__(self, *args: Any, user: str | None = None, hostname: str | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._redact_user = user
        self._redact_hostname = hostname

    async def capture_pane(self, capture_entire: bool = False) -> str:
        return redact_identity(
            await super().capture_pane(capture_entire=capture_entire), self._redact_user, self._redact_hostname
        )


async def _container_identity(environment: BaseEnvironment) -> tuple[str | None, str | None]:
    """The user and host names a shell prompt inside the container would show.

    Falls back to this process's own user and host names, which are the container's
    without --fakeroot (the containers run on this node, as this user).
    """
    user, hostname = getpass.getuser(), socket.gethostname()
    try:
        result = await environment.exec("id -un 2>/dev/null; hostname 2>/dev/null || cat /proc/sys/kernel/hostname")
        lines = [line.strip() for line in (result.stdout or "").splitlines() if line.strip()]
        if result.return_code == 0 and len(lines) >= 2:
            user, hostname = lines[0], lines[1]
    except Exception:
        pass
    return user, hostname


class Terminus2NemoGym(Terminus2):
    """Terminus2 variant that uses a NeMo Gym model server-compatible BaseLLM."""

    @staticmethod
    def name() -> str:
        return "terminus-2-nemo-gym"

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        max_turns: int | None = None,
        parser_name: str = "json",
        api_base: str | None = None,
        temperature: float = 0.7,
        reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "default"] | None = None,
        collect_rollout_details: bool = False,
        session_id: str | None = None,
        enable_summarize: bool = True,
        proactive_summarization_threshold: int = 8000,
        max_thinking_tokens: int | None = None,
        model_info: dict | None = None,
        trajectory_config: dict | None = None,
        tmux_pane_width: int = 160,
        tmux_pane_height: int = 40,
        store_all_messages: bool = False,
        record_terminal_session: bool = True,
        llm: BaseLLM | None = None,
        interleaved_thinking: bool = False,
        responses_create_params: dict[str, Any] | None = None,
        nemo_model_server_timeout_sec: float = 120.0,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        if llm is None:
            if model_name is None:
                raise ValueError("model_name is required for Terminus2NemoGym")
            if api_base is None:
                raise ValueError("api_base is required for Terminus2NemoGym when llm is not provided")

            llm = NemoGymLLM(
                model_name=model_name,
                api_base=api_base,
                collect_rollout_details=collect_rollout_details,
                model_info=model_info,
                responses_create_params=responses_create_params,
                timeout_sec=nemo_model_server_timeout_sec,
                # [CUSTOM] trial.py's AgentFactory.create_agent_from_config
                # passes the real per-trial logger (job.log FileHandler, DEBUG level)
                # as a `logger` kwarg, which lands in **kwargs here since this __init__
                # doesn't declare it explicitly. super().__init__() below still forwards
                # it on unchanged (normal self.logger wiring) -- reading it early too just
                # lets NemoGymLLM's own diagnostic logging land in the same job.log.
                logger=kwargs.get("logger"),
            )

        super().__init__(
            logs_dir=logs_dir,
            model_name=model_name,
            max_turns=max_turns,
            parser_name=parser_name,
            api_base=api_base,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            collect_rollout_details=collect_rollout_details,
            session_id=session_id,
            enable_summarize=enable_summarize,
            proactive_summarization_threshold=proactive_summarization_threshold,
            max_thinking_tokens=max_thinking_tokens,
            model_info=model_info,
            trajectory_config=trajectory_config,
            tmux_pane_width=tmux_pane_width,
            tmux_pane_height=tmux_pane_height,
            store_all_messages=store_all_messages,
            record_terminal_session=record_terminal_session,
            llm=llm,
            interleaved_thinking=interleaved_thinking,
            *args,
            **kwargs,
        )

    async def setup(self, environment: BaseEnvironment) -> None:
        """Terminus2.setup (harbor 9dddd797b) with a session that redacts the user and host names.

        [CUSTOM-HARBOR-REDACT-IDENTITY 2026-12-10] Same steps as the parent, except the
        TmuxSession is a _RedactingTmuxSession: see redact_identity.
        """
        if self._record_terminal_session:
            local_recording_path = environment.trial_paths.agent_dir / "recording.cast"
            remote_recording_path = EnvironmentPaths.agent_dir / "recording.cast"
        else:
            local_recording_path = None
            remote_recording_path = None

        user, hostname = await _container_identity(environment)
        self._session = _RedactingTmuxSession(
            session_name=self.name(),
            environment=environment,
            logging_path=EnvironmentPaths.agent_dir / "terminus_2.pane",
            local_asciinema_recording_path=local_recording_path,
            remote_asciinema_recording_path=remote_recording_path,
            pane_width=self._tmux_pane_width,
            pane_height=self._tmux_pane_height,
            user=user,
            hostname=hostname,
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
            # (laude-institute/harbor@8c040e1b, 2026-02-13) but absent from our pinned
            # commit (9dddd797b, 2026-01-27).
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

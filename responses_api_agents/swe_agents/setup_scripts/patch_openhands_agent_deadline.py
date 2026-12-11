#!/usr/bin/env python3
# Copyright (c) 2026 Domyn. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""[CUSTOM-SWE-AGENT-DEADLINE 2026-12-11] Stop the agent at a wall-clock deadline and keep its patch.

swe_agents runs OpenHands under `timeout swebench_agent_timeout`. When that fires, the whole
process is killed before complete_runtime() extracts the git patch and before output.jsonl
is written, so the episode had no patch to grade and was masked from training. Masking
rewards running out the clock: an episode heading for reward 0 (e.g. long, aimless
generations) left the loss instead of being trained as 0. harbor_agent grades what the agent
left after its own agent timeout (AgentTimeoutError); this does the same for SWE.

swe_agents exports NEMO_GYM_AGENT_DEADLINE (epoch seconds), set some grace seconds before the
hard `timeout`. From then on, a thread adds ChangeAgentStateAction(STOPPED) to the runtime's
event stream every few seconds until run_controller returns. That is how the OpenHands UI
stops an agent: the controller sets STOPPED, run_agent_until_done returns, and asyncio.run
cancels a model call still in flight (an aiohttp request through NemoGymClient). Then
process_instance goes on as after a normal finish: complete_runtime() interrupts any command
still running in the tmux pane and extracts the git patch, and output.jsonl is written with
error AGENT_DEADLINE_ERROR, which swe_agents' _classify_agent_error reads as
"wall_clock_timeout". The STOPPED event is re-sent because one sent before run_controller
subscribes to the event stream (runtime setup that ran past the deadline) would be lost.

Without NEMO_GYM_AGENT_DEADLINE nothing changes. Only touches
evaluation/benchmarks/swe_bench/run_infer.py (not openhands/), so no image rebuild is
needed. Idempotent: skipped once the file carries the marker.
"""

import sys
from pathlib import Path


MARKER = "CUSTOM-SWE-AGENT-DEADLINE 2026-12-11"
TAG = "[patch_openhands_agent_deadline]"
# The error run_infer.py records for an agent stopped at its deadline; swe_agents'
# _classify_agent_error matches its "NemoGymAgentDeadline" prefix.
AGENT_DEADLINE_ERROR_TEXT = "NemoGymAgentDeadline: the agent was stopped at its wall-clock deadline"

HELPER_ANCHOR = "def process_instance(\n"

HELPER = f'''# [{MARKER}] see swe_agents' setup_scripts/patch_openhands_agent_deadline.py.
AGENT_DEADLINE_ERROR = {AGENT_DEADLINE_ERROR_TEXT!r}


class _AgentDeadline:
    """Sends STOPPED to the agent once NEMO_GYM_AGENT_DEADLINE has passed, until stop()."""

    RESEND_SECONDS = 5.0

    def __init__(self, runtime: Runtime) -> None:
        import threading

        self._runtime = runtime
        self._done = threading.Event()
        self.reached = False
        deadline = os.environ.get('NEMO_GYM_AGENT_DEADLINE')
        self._deadline = float(deadline) if deadline else None
        self._thread = threading.Thread(target=self._run, daemon=True)
        if self._deadline is not None:
            self._thread.start()

    def _run(self) -> None:
        from openhands.core.schema import AgentState
        from openhands.events import EventSource
        from openhands.events.action import ChangeAgentStateAction

        if self._done.wait(max(0.0, self._deadline - time.time())):
            return
        self.reached = True
        logger.warning('Agent wall-clock deadline reached: stopping the agent to extract its patch.')
        while not self._done.is_set():
            try:
                self._runtime.event_stream.add_event(
                    ChangeAgentStateAction(AgentState.STOPPED), EventSource.ENVIRONMENT
                )
            except Exception as e:  # noqa: BLE001 -- keep trying until run_controller returns
                logger.warning(f'Could not send STOPPED at the deadline: {{e}}')
            self._done.wait(self.RESEND_SECONDS)

    def stop(self) -> None:
        self._done.set()


'''

OLD_RUN = """        state: State | None = asyncio.run(
            run_controller(
                config=config,
                initial_user_action=message_action,
                runtime=runtime,
                fake_user_response_fn=AGENT_CLS_TO_FAKE_USER_RESPONSE_FN[
                    metadata.agent_class
                ],
                replay_events=replay_events,
            )
        )
        end_time = time.perf_counter()
        print(f"run controller: {end_time - start_time} seconds", flush = True)
"""

NEW_RUN = f"""        # [{MARKER}] Stop the agent at NEMO_GYM_AGENT_DEADLINE, so that
        # complete_runtime() below still extracts its patch.
        agent_deadline = _AgentDeadline(runtime)
        try:
            state: State | None = asyncio.run(
                run_controller(
                    config=config,
                    initial_user_action=message_action,
                    runtime=runtime,
                    fake_user_response_fn=AGENT_CLS_TO_FAKE_USER_RESPONSE_FN[
                        metadata.agent_class
                    ],
                    replay_events=replay_events,
                )
            )
        finally:
            agent_deadline.stop()
        if agent_deadline.reached and state is not None:
            state.last_error = AGENT_DEADLINE_ERROR
        end_time = time.perf_counter()
        print(f"run controller: {{end_time - start_time}} seconds", flush = True)
"""


def patch_text(text: str) -> str:
    """The patched run_infer.py. Raises ValueError if an anchor is missing or not unique."""
    for name, anchor in (("process_instance definition", HELPER_ANCHOR), ("run_controller call", OLD_RUN)):
        if text.count(anchor) != 1:
            raise ValueError(f"expected exactly one {name}, found {text.count(anchor)}")
    text = text.replace(HELPER_ANCHOR, HELPER + HELPER_ANCHOR, 1)
    return text.replace(OLD_RUN, NEW_RUN, 1)


def patch_file(path: Path) -> bool:
    text = path.read_text()
    if MARKER in text:
        print(f"{TAG} {path} already patched, skipping.")
        return True
    try:
        patched = patch_text(text)
    except ValueError as e:
        print(f"{TAG} ERROR: {e} in {path}.", file=sys.stderr)
        return False
    path.write_text(patched)
    print(f"{TAG} Patched {path}.")
    return True


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: patch_openhands_agent_deadline.py <path-to-openhands-dir>", file=sys.stderr)
        sys.exit(1)

    target = Path(sys.argv[1]) / "evaluation" / "benchmarks" / "swe_bench" / "run_infer.py"
    if not target.is_file():
        print(f"{TAG} ERROR: {target} does not exist.", file=sys.stderr)
        sys.exit(1)

    if not patch_file(target):
        sys.exit(1)


if __name__ == "__main__":
    main()

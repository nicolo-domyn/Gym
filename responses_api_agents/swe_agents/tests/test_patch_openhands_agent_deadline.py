# Copyright (c) 2026 Domyn. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""[CUSTOM-SWE-AGENT-DEADLINE] setup_scripts/patch_openhands_agent_deadline.py."""

import importlib.util
import logging
import os
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from responses_api_agents.swe_agents.app import _classify_agent_error


_SCRIPT = Path(__file__).parents[1] / "setup_scripts" / "patch_openhands_agent_deadline.py"
_spec = importlib.util.spec_from_file_location("patch_openhands_agent_deadline", _SCRIPT)
patch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(patch)

# The parts of OpenHands' run_infer.py (fork 87fbbca) that the patch edits.
RUN_INFER = (
    "import asyncio\n"
    "\n"
    "def process_instance(\n"
    "    instance,\n"
    "):\n"
    "    try:\n"
    "        start_time = time.perf_counter()\n" + patch.OLD_RUN + "\n"
    "        return_val = complete_runtime_fn(runtime, instance)\n"
    "    finally:\n"
    "        runtime.close()\n"
)


def test_patch_is_idempotent_and_parses(tmp_path: Path) -> None:
    target = tmp_path / "evaluation" / "benchmarks" / "swe_bench" / "run_infer.py"
    target.parent.mkdir(parents=True)
    target.write_text(RUN_INFER)

    assert patch.patch_file(target)
    patched = target.read_text()
    assert patch.MARKER in patched
    assert "agent_deadline.stop()" in patched
    compile(patched, str(target), "exec")

    assert patch.patch_file(target)
    assert target.read_text() == patched


def test_patch_refuses_unknown_text(tmp_path: Path) -> None:
    target = tmp_path / "run_infer.py"
    target.write_text("def process_instance(\n):\n    pass\n")
    assert not patch.patch_file(target)
    assert "_AgentDeadline" not in target.read_text()


def test_deadline_error_is_classified_as_wall_clock_timeout() -> None:
    assert _classify_agent_error(patch.AGENT_DEADLINE_ERROR_TEXT) == "wall_clock_timeout"


@pytest.fixture
def agent_deadline_cls(monkeypatch):
    """_AgentDeadline from the patch, run against stand-ins for the OpenHands modules it imports."""
    schema = types.ModuleType("openhands.core.schema")
    schema.AgentState = types.SimpleNamespace(STOPPED="stopped")
    events = types.ModuleType("openhands.events")
    events.EventSource = types.SimpleNamespace(ENVIRONMENT="environment")
    action = types.ModuleType("openhands.events.action")
    action.ChangeAgentStateAction = lambda state: ("change_agent_state", state)
    for name, module in {
        "openhands": types.ModuleType("openhands"),
        "openhands.core": types.ModuleType("openhands.core"),
        "openhands.core.schema": schema,
        "openhands.events": events,
        "openhands.events.action": action,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    namespace = {"os": os, "time": time, "logger": logging.getLogger("test"), "Runtime": object}
    exec(patch.HELPER, namespace)
    monkeypatch.setattr(namespace["_AgentDeadline"], "RESEND_SECONDS", 0.01)
    return namespace["_AgentDeadline"]


class _Runtime:
    def __init__(self) -> None:
        self.events = []
        self.sent = threading.Event()
        self.event_stream = self

    def add_event(self, event, source) -> None:
        self.events.append((event, source))
        self.sent.set()


def test_deadline_sends_stopped_until_stopped(agent_deadline_cls, monkeypatch) -> None:
    monkeypatch.setenv("NEMO_GYM_AGENT_DEADLINE", str(time.time() + 0.05))
    runtime = _Runtime()
    deadline = agent_deadline_cls(runtime)
    assert runtime.sent.wait(5)
    time.sleep(0.05)
    deadline.stop()
    deadline._thread.join(5)

    assert deadline.reached
    assert len(runtime.events) >= 2  # re-sent until run_controller returns
    assert set(runtime.events) == {(("change_agent_state", "stopped"), "environment")}


def test_no_stop_before_the_deadline(agent_deadline_cls, monkeypatch) -> None:
    monkeypatch.setenv("NEMO_GYM_AGENT_DEADLINE", str(time.time() + 60))
    runtime = _Runtime()
    deadline = agent_deadline_cls(runtime)
    deadline.stop()
    deadline._thread.join(5)

    assert not deadline.reached
    assert runtime.events == []


def test_no_deadline_without_the_variable(agent_deadline_cls, monkeypatch) -> None:
    monkeypatch.delenv("NEMO_GYM_AGENT_DEADLINE", raising=False)
    deadline = agent_deadline_cls(_Runtime())
    assert not deadline._thread.is_alive()
    deadline.stop()
    assert not deadline.reached

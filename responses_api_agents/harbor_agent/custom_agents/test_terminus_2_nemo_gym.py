# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import ast
import asyncio
import inspect
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from harbor.agents.terminus_2.terminus_2 import Terminus2
from harbor.agents.terminus_2.tmux_session import TmuxSession

from responses_api_agents.harbor_agent.custom_agents.llms.nemo_gym_llm import NemoGymLLM
from responses_api_agents.harbor_agent.custom_agents.terminus_2_nemo_gym import (
    Terminus2NemoGym,
    _RedactingTmuxSession,
    redact_identity,
)


def test_attach_routed_experts_matches_by_rollout_details_not_call_order():
    llm = NemoGymLLM(model_name="test-model", api_base="http://localhost:8000/v1")
    unmatched_route = [[[1]]]
    matched_route = [[[2]]]
    llm._store_routed_experts_for_rollout_details([1], [10], [-0.1], unmatched_route)
    llm._store_routed_experts_for_rollout_details([2], [20], [-0.2], matched_route)

    metrics = SimpleNamespace(
        prompt_token_ids=[2],
        completion_token_ids=[20],
        logprobs=[-0.2],
        extra=None,
    )

    agent = Terminus2NemoGym.__new__(Terminus2NemoGym)
    agent._llm = llm
    agent._trajectory_steps = [
        SimpleNamespace(source="agent", metrics=metrics),
    ]
    agent._dump_trajectory = MagicMock()

    Terminus2NemoGym._attach_routed_experts_to_trajectory(agent)

    assert metrics.extra == {"routed_experts": matched_route}
    agent._dump_trajectory.assert_called_once()


def test_attach_routed_experts_skips_steps_without_rollout_details():
    llm = NemoGymLLM(model_name="test-model", api_base="http://localhost:8000/v1")
    llm._store_routed_experts_for_rollout_details([1], [10], [-0.1], [[[1]]])

    metrics = SimpleNamespace(extra={})

    agent = Terminus2NemoGym.__new__(Terminus2NemoGym)
    agent._llm = llm
    agent._trajectory_steps = [
        SimpleNamespace(source="agent", metrics=None),
        SimpleNamespace(source="agent", metrics=metrics),
    ]
    agent._dump_trajectory = MagicMock()

    Terminus2NemoGym._attach_routed_experts_to_trajectory(agent)

    assert metrics.extra == {}
    agent._dump_trajectory.assert_not_called()


def test_redact_identity_mount_table():
    """The cluster user in the host side of the binds (mountinfo, findmnt) becomes the container's user."""
    mountinfo = (
        "812 790 0:52 /fast/BOOST_EUROPA/jdoe/harbor_scratch/123/singularity_scratch_x/scratch/app /app rw\n"
        "813 790 0:52 /fast/BOOST_EUROPA/jdoe/harbor_jobs/t1/agent /logs/agent rw\n"
    )
    assert redact_identity(mountinfo, "jdoe", "lrdn0001") == mountinfo.replace("/jdoe/", "/user/")


def test_redact_identity_full_hostname_and_short_name():
    text = "TARGET SOURCE\n/app lrdn0001.leonardo.local:/fast[/x]\nnode lrdn0001"
    assert redact_identity(text, "jdoe", "lrdn0001.leonardo.local") == (
        "TARGET SOURCE\n/app sandbox:/fast[/x]\nnode sandbox"
    )


def test_redact_identity_leaves_longer_words_and_neutral_names_alone():
    text = "user@sandbox:/app$ echo jdoex xjdoe jdoe-x lrdn00012"
    assert redact_identity(text, "jdoe", "lrdn0001") == text
    assert redact_identity("root@x:/# ls /root", "root", None) == "root@x:/# ls /root"
    assert redact_identity("localhost:8000", None, "localhost") == "localhost:8000"
    assert redact_identity("", "jdoe", "lrdn0001") == ""


def test_redacting_session_hides_this_process_identity():
    """The session redacts the names of the user and node the containers run as."""
    session = _RedactingTmuxSession.__new__(_RedactingTmuxSession)
    with patch.object(TmuxSession, "__init__", return_value=None):
        _RedactingTmuxSession.__init__(session)
    session._redact_user, session._redact_hostname = "jdoe", "lrdn0001"
    with patch.object(TmuxSession, "capture_pane", AsyncMock(return_value="/jdoe/harbor_scratch on lrdn0001")):
        assert asyncio.run(session.capture_pane(capture_entire=True)) == "/user/harbor_scratch on sandbox"


def test_setup_uses_redacting_session_and_matches_parent():
    """setup() starts a _RedactingTmuxSession with the parent's arguments; the parent is the pinned copy."""
    agent = SimpleNamespace(
        _record_terminal_session=False,
        name=lambda: "terminus-2-nemo-gym",
        _tmux_pane_width=160,
        _tmux_pane_height=40,
    )
    environment = SimpleNamespace(trial_paths=SimpleNamespace(agent_dir=Path("/x")))
    with (
        patch.object(TmuxSession, "__init__", return_value=None) as init,
        patch.object(TmuxSession, "start", AsyncMock()) as start,
    ):
        asyncio.run(Terminus2NemoGym.setup(agent, environment))
    assert isinstance(agent._session, _RedactingTmuxSession)
    assert (
        init.call_args.kwargs["pane_width"] == 160 and init.call_args.kwargs["session_name"] == "terminus-2-nemo-gym"
    )
    start.assert_awaited_once()
    # Our setup() copies Terminus2.setup but for the session class: fail when a harbor bump changes it.
    assert _body(Terminus2NemoGym.setup).replace("_RedactingTmuxSession(", "TmuxSession(") == _body(Terminus2.setup)


def _body(function) -> str:
    """The function's statements without its docstring, normalized by ast.unparse."""
    body = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0].body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    return ast.unparse(ast.Module(body=body, type_ignores=[]))

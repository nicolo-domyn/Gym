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
import json
from pathlib import Path
from typing import Tuple
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from nemo_gym.base_responses_api_agent import AggregateMetricsRequest
from nemo_gym.server_utils import ServerClient
from responses_api_agents.tau2.app import (
    ModelServerRef,
    Tau2Agent,
    Tau2Config,
)


class TestApp:
    def _dummy_server(self) -> Tuple[Tau2Config, Tau2Agent]:
        config = Tau2Config(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            model_server=ModelServerRef(
                type="responses_api_models",
                name="",
            ),
            user_model_server=ModelServerRef(
                type="responses_api_models",
                name="",
            ),
            max_steps=4,
        )
        server = Tau2Agent(config=config, server_client=MagicMock(spec=ServerClient))

        return config, server

    def test_sanity(self) -> None:
        self._dummy_server()

    def test_sanity_query_input(self) -> None:
        example_jsonl = Path(__file__).parent.parent / "data" / "example.jsonl"
        with example_jsonl.open() as f:
            data = list(map(json.loads, f))

        _, server = self._dummy_server()

        app = server.setup_webserver()
        client = TestClient(app)

        async_openai_mock = MagicMock()
        async_openai_mock.create_chat_completion = AsyncMock(
            return_value={
                "id": "chtcmpl-123",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "index": 0,
                        "message": {"content": "<think>thinking</think>hello", "role": "assistant", "tool_calls": []},
                    }
                ],
                "created": 0,
                "model": "dummy_model",
                "object": "chat.completion",
                "usage": {"completion_tokens": 0, "prompt_tokens": 0, "total_tokens": 0},
            },
        )

        with (
            patch("responses_api_agents.tau2.app.get_server_url", return_value="dummy base url"),
            patch("tau2.utils.llm_utils.NeMoGymAsyncOpenAI", return_value=async_openai_mock),
        ):
            response = client.post("/run", json=data[0])

        actual_response_dict = response.json()
        expected_response_dict = json.loads((Path(__file__).parent / "test_data.json").read_text())
        # with open("temp.json", "w") as f:
        #     json.dump(actual_response_dict, f, indent=4)

        def _clean(d):
            d["result"].pop("duration")
            d["result"].pop("end_time")
            d["result"].pop("id")
            d["result"].pop("start_time")
            d["result"].pop("timestamp")
            for m in d["result"]["messages"] + (d["result"].get("agent_messages") or []):
                m.pop("timestamp")
                m.pop("generation_time_seconds", None)

            d["response"].pop("created_at")

            for o in d["response"]["output"]:
                o.pop("id", None)

            for o in d["responses_create_params"]["input"]:
                o.pop("id", None)

            d["duration"] = 0.0

            return d

        assert _clean(expected_response_dict) == _clean(actual_response_dict)

    def test_run_returns_policy_token_ids(self) -> None:
        """A multi-turn episode with a tool call keeps the policy token IDs that NeMo RL trains on."""
        example_jsonl = Path(__file__).parent.parent / "data" / "example.jsonl"
        with example_jsonl.open() as f:
            row = json.loads(f.readline())

        config = Tau2Config(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
            user_model_server=ModelServerRef(type="responses_api_models", name="user_model"),
            max_steps=10,
        )
        server = Tau2Agent(config=config, server_client=MagicMock(spec=ServerClient))
        client = TestClient(server.setup_webserver())

        policy_requests = []
        policy_turns = [
            {
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "find_user_id_by_email", "arguments": '{"email": "a@b.com"}'},
                    }
                ],
            },
            # States the task's communicate_info exactly, so grading needs no judge model.
            {"content": "<think>found it</think>Your order total is 286422338955.", "tool_calls": []},
        ]

        async def policy_completion(**kwargs):
            """Continue from the exact tokens of the last policy turn, like the NeMo RL vLLM server."""
            policy_requests.append(kwargs)
            prefix = []
            for message in reversed(kwargs["messages"]):
                if "prompt_token_ids" in message:
                    prefix = message["prompt_token_ids"] + message["generation_token_ids"]
                    break
            turn = len(policy_requests)
            message = {"role": "assistant", **policy_turns[turn - 1]}
            message["prompt_token_ids"] = prefix + [1000 * turn + 1, 1000 * turn + 2]
            message["generation_token_ids"] = [1000 * turn + 3, 1000 * turn + 4]
            message["generation_log_probs"] = [-0.5, -0.25]
            return {
                "id": f"chtcmpl-policy-{turn}",
                "choices": [{"finish_reason": "stop", "index": 0, "message": message}],
                "created": 0,
                "model": "policy",
                "object": "chat.completion",
                "usage": {
                    "completion_tokens": 2,
                    "prompt_tokens": len(message["prompt_token_ids"]),
                    "total_tokens": 0,
                },
            }

        user_replies = iter(["My email is a@b.com, please cancel my order.", "###STOP###"])

        async def user_completion(**kwargs):
            return {
                "id": "chtcmpl-user",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "index": 0,
                        "message": {"role": "assistant", "content": next(user_replies), "tool_calls": []},
                    }
                ],
                "created": 0,
                "model": "user",
                "object": "chat.completion",
                "usage": {"completion_tokens": 0, "prompt_tokens": 0, "total_tokens": 0},
            }

        def model_client(base_url, api_key):
            client = MagicMock()
            is_policy = "policy_model" in base_url
            client.create_chat_completion = AsyncMock(side_effect=policy_completion if is_policy else user_completion)
            return client

        with (
            patch("responses_api_agents.tau2.app.get_server_url", side_effect=lambda name: f"http://{name}"),
            patch("tau2.utils.llm_utils.NeMoGymAsyncOpenAI", side_effect=model_client),
        ):
            response = client.post("/run", json=row)

        assert response.status_code == 200, response.text
        assert len(policy_requests) == 2

        # The second policy request sends back the token IDs of the first policy turn.
        (first_turn,) = [m for m in policy_requests[1]["messages"] if "generation_token_ids" in m]
        assert first_turn["generation_token_ids"] == [1003, 1004]

        # Every policy turn reaches the response with its token IDs, and the fixed greeting does not.
        output = response.json()["response"]["output"]
        trained = [item for item in output if "generation_token_ids" in item]
        assert [item["type"] for item in trained] == ["function_call", "message"]
        assert [item["generation_token_ids"] for item in trained] == [[1003, 1004], [2003, 2004]]
        assert all("generation_token_ids" not in item for item in response.json()["responses_create_params"]["input"])

        # NeMo RL requires each policy turn to extend the tokens of the turn before it.
        seen = []
        for item in trained:
            assert item["prompt_token_ids"][: len(seen)] == seen
            seen = item["prompt_token_ids"] + item["generation_token_ids"]

    async def test_compute_metrics(self) -> None:
        example_rollouts_fpath = Path(__file__).parent.parent / "data" / "example_rollouts.jsonl"
        with example_rollouts_fpath.open() as f:
            rollouts = list(map(json.loads, f))

        _, server = self._dummy_server()

        actual_metrics = server.compute_metrics([rollouts])
        expected_metrics = {
            "macro_average": 1.0,
            "telecom/num_samples_unique": 1,
            "retail/num_samples_total": 1,
            "telecom/num_samples_total": 3,
            "airline/num_samples_total": 1,
            "retail/reward": 1.0,
            "telecom/reward": 1.0,
            "airline/reward": 1.0,
            "telecom/service_issue/reward": 1.0,
            "retail/trajectory_termination_reason/user_stop/count": 1,
            "telecom/trajectory_termination_reason/user_stop/count": 3,
            "airline/trajectory_termination_reason/user_stop/count": 1,
            "trajectory_termination_reason/user_stop/count": 5,
            "trajectory_termination_reason/user_stop/pct": 1.0,
            "message_finish_reason/tool_calls/count": 20,
            "message_finish_reason/stop/count": 5,
            "message_finish_reason/tool_calls/pct": 0.8,
            "message_finish_reason/stop/pct": 0.2,
            "trajectory_transfer_to_human_agents/count": 4,
            "trajectory_transfer_to_human_agents/pct": 0.8,
            "tool_call_hallucination/count/total": 0,
            "trajectory_missing_tool_call/count": 0,
            "trajectory_missing_tool_call/pct": 0.0,
            "messages_with_incomplete_reasoning/count": 0,
            "messages_with_incomplete_reasoning/pct": 0.0,
        }
        assert expected_metrics == actual_metrics

        actual_aggregate_metrics = await server.aggregate_metrics(AggregateMetricsRequest(verify_responses=rollouts))
        expected_key_aggregate_metrics = {
            "mean/reward": 1.0,
            "macro_average": 1.0,
            "airline/num_samples_unique": 1,
            "telecom/num_samples_unique": 3,
            "retail/num_samples_unique": 1,
            "airline/num_samples_total": 1,
            "telecom/num_samples_total": 3,
            "retail/num_samples_total": 1,
            "airline/reward": 1.0,
            "telecom/reward": 1.0,
            "retail/reward": 1.0,
            "telecom/service_issue/reward": 1.0,
            "airline/trajectory_termination_reason/user_stop/count": 1,
            "telecom/trajectory_termination_reason/user_stop/count": 3,
            "retail/trajectory_termination_reason/user_stop/count": 1,
            "trajectory_termination_reason/user_stop/count": 5,
            "trajectory_termination_reason/user_stop/pct": 1.0,
            "message_finish_reason/tool_calls/count": 20,
            "message_finish_reason/stop/count": 5,
            "message_finish_reason/tool_calls/pct": 0.8,
            "message_finish_reason/stop/pct": 0.2,
            "trajectory_transfer_to_human_agents/count": 4,
            "trajectory_transfer_to_human_agents/pct": 0.8,
            "tool_call_hallucination/count/total": 0,
            "trajectory_missing_tool_call/count": 0,
            "trajectory_missing_tool_call/pct": 0.0,
            "messages_with_incomplete_reasoning/count": 0,
            "messages_with_incomplete_reasoning/pct": 0.0,
        }
        assert expected_key_aggregate_metrics == actual_aggregate_metrics.key_metrics

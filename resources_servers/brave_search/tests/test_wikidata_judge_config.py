# Copyright (c) 2026 Domyn. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import yaml

from nemo_gym.openai_utils import NeMoGymResponseCreateParamsNonStreaming


CONFIG_FPATH = Path(__file__).resolve().parents[1] / "configs/wikidata_judge.yaml"


def _judge_params() -> NeMoGymResponseCreateParamsNonStreaming:
    config = yaml.safe_load(CONFIG_FPATH.read_text())
    judge = config["wikidata_judge"]["resources_servers"]["equivalence_llm_judge"]
    return NeMoGymResponseCreateParamsNonStreaming.model_validate(judge["judge_responses_create_params"])


def test_judge_is_greedy_with_an_output_cap() -> None:
    params = _judge_params()
    assert params.temperature == 0.0
    # Greedy decoding can loop; without a cap a looping call runs to the context limit.
    assert params.max_output_tokens is not None
    assert params.max_output_tokens <= 8192


def test_judge_opts_out_of_the_on_policy_sampling_check() -> None:
    # The judge shares `policy_model` with the rollouts. NeMo-RL rejects a temperature
    # other than the training one unless the request carries this flag, so the two
    # settings must stay together.
    params = _judge_params()
    extra_body = json.loads(params.metadata["extra_body"])
    assert extra_body == {"allow_off_policy_sampling": True}

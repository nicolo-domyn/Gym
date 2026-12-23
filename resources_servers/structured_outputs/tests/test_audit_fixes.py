"""[CUSTOM] Fixes from the 2026-12 code+IF environment audit: keep_schema_required, honor_nullable,
yaml_core_schema. honor_nullable and yaml_core_schema are on by default, keep_schema_required is opt-in; _old() is
the server with all three off (the previous grading)."""

import asyncio
import json
from unittest.mock import MagicMock

import pytest

from nemo_gym.server_utils import ServerClient

from resources_servers.structured_outputs.app import (
    SchemaType,
    StructuredOutputsResourcesServer,
    StructuredOutputsResourcesServerConfig,
    StructuredOutputsVerifyRequest,
    ungrounded_identifiers,
)


def _server(**flags) -> StructuredOutputsResourcesServer:
    config = StructuredOutputsResourcesServerConfig(host="0.0.0.0", port=8080, entrypoint="", name="", **flags)
    return StructuredOutputsResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def _old() -> StructuredOutputsResourcesServer:
    return _server(keep_schema_required=False, honor_nullable=False, yaml_core_schema=False)


SCHEMA_OPTIONAL = json.dumps(
    {
        "type": "object",
        "properties": {"name": {"type": "string"}, "nickname": {"type": "string"}},
        "required": ["name"],
    }
)


def _score(server, schema_type, schema, text):
    return server.evaluate_structured_output_response(SchemaType(schema_type), schema, text)[0]


def test_old_grading_requires_every_property():
    assert _score(_old(), "json", SCHEMA_OPTIONAL, '{"name": "Ada"}') == 0.0


def test_defaults():
    # keep_schema_required is opt-in: every property stays required by default
    assert _score(_server(), "json", SCHEMA_OPTIONAL, '{"name": "Ada"}') == 0.0
    # honor_nullable and yaml_core_schema are on by default
    nullable = json.dumps(
        {"type": "object", "properties": {"end_date": {"type": "string", "nullable": True}}, "required": ["end_date"]}
    )
    assert _score(_server(), "json", nullable, '{"end_date": null}') == 1.0
    assert _score(_server(), "yaml", YAML_SCHEMA, YAML_ANSWER) == 1.0


def test_keep_schema_required_allows_optional_fields():
    server = _server(keep_schema_required=True)
    assert _score(server, "json", SCHEMA_OPTIONAL, '{"name": "Ada"}') == 1.0
    assert _score(server, "json", SCHEMA_OPTIONAL, '{"name": "Ada", "nickname": "A"}') == 1.0
    # required fields still required, extra fields still rejected
    assert _score(server, "json", SCHEMA_OPTIONAL, '{"nickname": "A"}') == 0.0
    assert _score(server, "json", SCHEMA_OPTIONAL, '{"name": "Ada", "age": 3}') == 0.0


def test_keep_schema_required_applies_to_nested_and_array_items():
    schema = json.dumps(
        {
            "type": "object",
            "properties": {
                "people": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                        "required": ["name"],
                    },
                }
            },
            "required": ["people"],
        }
    )
    server = _server(keep_schema_required=True)
    assert _score(server, "json", schema, '{"people": [{"name": "A"}, {"name": "B", "age": 2}]}') == 1.0
    assert _score(server, "json", schema, '{"people": [{"name": "A", "extra": 1}]}') == 0.0


def test_property_named_properties_is_not_corrupted():
    schema = json.dumps(
        {
            "type": "object",
            "properties": {
                "type": {"type": "string"},
                "properties": {"type": "object", "properties": {"label": {"type": "string"}}, "required": ["label"]},
            },
            "required": ["type", "properties"],
        }
    )
    answer = '{"type": "Feature", "properties": {"label": "x"}}'
    assert _score(_old(), "json", schema, answer) == 0.0  # old walk writes into the properties map
    assert _score(_server(), "json", schema, answer) == 1.0  # default: corrected walk (honor_nullable on)
    assert _score(_server(keep_schema_required=True), "json", schema, answer) == 1.0


@pytest.mark.parametrize("nullable", [True, "true"])
def test_honor_nullable(nullable):
    schema = json.dumps(
        {
            "type": "object",
            "properties": {"end_date": {"type": "string", "nullable": nullable}},
            "required": ["end_date"],
        }
    )
    assert _score(_old(), "json", schema, '{"end_date": null}') == 0.0
    server = _server(honor_nullable=True)
    assert _score(server, "json", schema, '{"end_date": null}') == 1.0
    assert _score(server, "json", schema, '{"end_date": "2024-01-01"}') == 1.0
    assert _score(server, "json", schema, '{"end_date": 3}') == 0.0


def test_honor_nullable_enum():
    schema = json.dumps(
        {"type": "object", "properties": {"s": {"type": "string", "enum": ["a", "b"], "nullable": True}}}
    )
    assert _score(_server(honor_nullable=True), "json", schema, '{"s": null}') == 1.0


YAML_SCHEMA = json.dumps(
    {
        "type": "object",
        "properties": {
            "date": {"type": "string"},
            "time": {"type": "string"},
            "answer": {"type": "string"},
            "count": {"type": "integer"},
            "ratio": {"type": "number"},
            "ok": {"type": "boolean"},
        },
        "required": ["date", "time", "answer", "count", "ratio", "ok"],
    }
)
YAML_ANSWER = "date: 2023-10-15\ntime: 15:00\nanswer: yes\ncount: 007\nratio: 1.5e3\nok: true\n"


def test_yaml_core_schema():
    assert _score(_old(), "yaml", YAML_SCHEMA, YAML_ANSWER) == 0.0  # YAML 1.1: date, 900, True
    assert _score(_server(yaml_core_schema=True), "yaml", YAML_SCHEMA, YAML_ANSWER) == 1.0


def test_yaml_core_schema_types():
    server = _server(yaml_core_schema=True)
    parsed = server.parse_content(SchemaType.YAML, "a: 0x1F\nb: -2\nc: .inf\nd: False\ne: on\nf: 2023-10-15\ng: 1_000")
    assert parsed["a"] == 31 and parsed["b"] == -2 and parsed["c"] == float("inf") and parsed["d"] is False
    assert parsed["e"] == "on" and parsed["f"] == "2023-10-15" and parsed["g"] == "1_000"


# grounded_identifiers (2026-12-21 code+IF rollout audit): invented emails, URLs and phone numbers fail.

DOC = (
    "Coordinated by Maria Gomez (m.gomez@email.com, phone (555) 234-5678). "
    "Details at www.Example.org/events/ and https://tickets.example.org/a?x=1&y=2."
)


@pytest.mark.parametrize(
    "answer,missing",
    [
        ('{"email": "M.Gomez@email.com"}', []),
        ('{"email": "j.lee@email.com"}', ["j.lee@email.com"]),
        ('{"site": "https://example.org/events"}', []),
        ("<url>https://tickets.example.org/a?x=1&amp;y=2</url>", []),
        ('{"site": "https://www.example.com"}', ["https://www.example.com"]),
        ('{"phone": "+1 555-234-5678"}', []),
        ("phone: 5552345678", []),
        ('{"phoneNumber": "+15551234567"}', ["+15551234567"]),
        ('{"population": 5551234567}', []),  # only numbers next to a phone-like key count
    ],
)
def test_ungrounded_identifiers(answer, missing):
    assert ungrounded_identifiers(answer, DOC) == missing


def _verify_text(server, answer, problem_type=None):
    schema = json.dumps({"type": "object", "properties": {"email": {"type": "string"}}, "required": ["email"]})
    request = StructuredOutputsVerifyRequest.model_validate(
        {
            "responses_create_params": {"input": [{"role": "user", "content": "Extract: " + DOC}]},
            "response": {
                "id": "r",
                "created_at": 0.0,
                "model": "m",
                "object": "response",
                "output": [
                    {
                        "id": "msg",
                        "content": [{"annotations": [], "text": answer, "type": "output_text"}],
                        "role": "assistant",
                        "status": "completed",
                        "type": "message",
                    }
                ],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
            },
            "schema_str": schema,
            "schema_type": "json",
            "problem_type": problem_type,
        }
    )
    return asyncio.run(server.verify(request))


def test_grounded_identifiers_in_verify():
    server = _server()
    assert _verify_text(server, '{"email": "m.gomez@email.com"}').reward == 1.0
    invented = _verify_text(server, '{"email": "jamie.chen@example.com"}')
    assert invented.reward == 0.0 and invented.error_type == "ungrounded_identifier"
    # "Create sample data matching the schema" asks for made-up values
    assert _verify_text(server, '{"email": "jamie.chen@example.com"}', problem_type="schema_only").reward == 1.0
    assert _verify_text(_server(grounded_identifiers=False), '{"email": "jamie.chen@example.com"}').reward == 1.0

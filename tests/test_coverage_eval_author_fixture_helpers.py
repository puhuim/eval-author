from __future__ import annotations

import importlib.util
import json
import shlex
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest


SCRIPTS = (
    Path(__file__).resolve().parents[1]
    / "skills"
    / "eval-author-trace-environment"
    / "scripts"
)


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fixture_compiler = _load(
    "coverage_eval_author_fixture_compiler",
    SCRIPTS / "fixture_compiler.py",
)
mock_registration = _load(
    "coverage_eval_author_mock_registration",
    SCRIPTS / "mock_registration.py",
)


def _tool() -> dict:
    return {
        "tool_id": "tool-1",
        "scope": {"trajectory_path": "$", "server": "server"},
        "name": "example",
        "definition_status": "complete",
        "definition": {
            "name": "example",
            "inputSchema": {"type": "object"},
        },
        "normalized_definition": {
            "name": "example",
            "inputSchema": {"type": "object"},
        },
        "read_only": True,
        "read_only_evidence": "mcp_annotation",
        "calls": [
            {
                "trajectory_path": "$",
                "step_id": 1,
                "tool_call_id": "call-1",
                "arguments": {},
                "arguments_status": "object",
                "matching_observations": [
                    {"source_call_id": "call-1", "content": "ok"}
                ],
            }
        ],
        "uncertainties": [],
    }


def _inventory(tool: dict | None = None) -> dict:
    tools = [tool if tool is not None else _tool()]
    return {
        "schema": fixture_compiler.INVENTORY_SCHEMA,
        "safe_atif_sha256": "sha256:source",
        "tool_count": len(tools),
        "call_count": sum(len(item["calls"]) for item in tools),
        "unresolved_call_count": 0,
        "unresolved_calls": [],
        "tools": tools,
    }


def _overrides(inventory: dict, entry: dict) -> dict:
    return {
        "schema": fixture_compiler.OVERRIDES_SCHEMA,
        "inventory_sha256": fixture_compiler.json_sha256(inventory),
        "reviewer_kind": "agent",
        "entries": [entry],
    }


def _entry(inventory: dict) -> dict:
    tool = inventory["tools"][0]
    return {
        "tool_id": tool["tool_id"],
        "input_schema": {"type": "object"},
        "note": "reviewed",
        "evidence": [
            {
                "trajectory_path": call["trajectory_path"],
                "step_id": call["step_id"],
                "tool_call_id": call["tool_call_id"],
            }
            for call in tool["calls"]
        ],
    }


def _requested(*decisions: dict) -> dict:
    return {
        "schema": fixture_compiler.DECISIONS_SCHEMA,
        "decisions": list(decisions),
    }


def test_fixture_definition_helpers_cover_fallback_encodings():
    assert fixture_compiler._definition_name(
        {"function": {"name": "  nested  "}}
    ) == "nested"
    assert fixture_compiler._definition_schema(
        {"function": {"parameters": {"type": "object"}}}
    ) == {"type": "object"}
    assert fixture_compiler._definition_description(
        {"function": {"description": "  nested description  "}}
    ) == "nested description"
    assert fixture_compiler._definition_annotations(
        {"function": {"annotations": {"readOnlyHint": True}}}
    ) == {"readOnlyHint": True}
    assert fixture_compiler._definitions_equivalent(
        {"unrecognized": 1}, {"unrecognized": 1}
    )
    assert fixture_compiler._schema_problem(
        {"type": "object", "$schema": 42}, []
    ) == "input_schema_invalid"


def test_inventory_skips_malformed_definitions_steps_calls_and_children():
    inventory = fixture_compiler.derive_tool_call_inventory(
        {
            "agent": {
                "tool_definitions": [
                    None,
                    {"description": "missing name"},
                    {
                        "name": "example",
                        "inputSchema": {"type": "object"},
                    },
                ]
            },
            "steps": [
                None,
                {
                    "tool_calls": [
                        None,
                        {
                            "tool_call_id": "call-1",
                            "function_name": "example",
                            "arguments": {},
                        },
                    ],
                    "observation": {
                        "results": [{"source_call_id": "call-1", "content": "ok"}]
                    },
                },
            ],
            "subagent_trajectories": [None],
        },
        safe_atif_sha256="sha256:source",
    )
    assert inventory["tool_count"] == 1
    assert inventory["call_count"] == 1


def test_plan_schema_override_validation_branches():
    inventory = _inventory()
    entry = _entry(inventory)

    with pytest.raises(ValueError, match="reviewed and bound"):
        fixture_compiler.derive_tool_call_plan(inventory, {})

    invalid_fields = _overrides(inventory, {"tool_id": "tool-1"})
    with pytest.raises(ValueError, match="fields do not match"):
        fixture_compiler.derive_tool_call_plan(inventory, invalid_fields)

    unknown = _overrides(inventory, {**entry, "tool_id": "tool-unknown"})
    with pytest.raises(ValueError, match="unknown or duplicate"):
        fixture_compiler.derive_tool_call_plan(inventory, unknown)

    duplicate = _overrides(inventory, entry)
    duplicate["entries"].append(deepcopy(entry))
    with pytest.raises(ValueError, match="unknown or duplicate"):
        fixture_compiler.derive_tool_call_plan(inventory, duplicate)

    redacted = _overrides(
        inventory,
        {**entry, "input_schema": {"type": "object", "description": "<redacted: key>"}},
    )
    with pytest.raises(ValueError, match="unredacted input schema"):
        fixture_compiler.derive_tool_call_plan(inventory, redacted)

    invalid_schema = _overrides(
        inventory,
        {**entry, "input_schema": {"type": "array"}},
    )
    with pytest.raises(ValueError, match="input_schema_invalid"):
        fixture_compiler.derive_tool_call_plan(inventory, invalid_schema)

    valid = _overrides(inventory, entry)
    plan = fixture_compiler.derive_tool_call_plan(inventory, valid)
    assert plan["schema_overrides_sha256"] == fixture_compiler.json_sha256(valid)


def test_plan_replay_name_collision_suffix_and_non_mcp_scenario():
    tool = _tool()
    tool["name"] = "duplicate name"
    tool["normalized_definition"]["name"] = "duplicate name"
    inventory = _inventory(tool)
    inventory["tools"].append(deepcopy(tool))

    plan = fixture_compiler.derive_tool_call_plan(inventory)
    base = "replay_" + tool["tool_id"].replace("-", "_")
    assert [item["replay_name"] for item in plan["tools"]] == [
        base,
        f"{base}_1",
    ]

    scenario = fixture_compiler.build_mcp_scenario(
        {
            "unknown_call_policy": "error",
            "tools": [{"adapter": "http"}],
        }
    )
    assert scenario["tools"] == []


def test_access_decision_validation_branches():
    inventory = _inventory()
    plan = fixture_compiler.derive_tool_call_plan(inventory)
    good = {
        "name": "example",
        "access": "none",
        "adapter": None,
        "note": "not needed",
    }

    with pytest.raises(ValueError, match="versioned contract"):
        fixture_compiler.resolve_tool_access(
            inventory, plan, {}, reviewer_kind="agent"
        )
    with pytest.raises(ValueError, match="decisions list"):
        fixture_compiler.resolve_tool_access(
            inventory,
            plan,
            {"schema": fixture_compiler.DECISIONS_SCHEMA, "decisions": "bad"},
            reviewer_kind="agent",
        )
    with pytest.raises(ValueError, match="reviewer_kind"):
        fixture_compiler.resolve_tool_access(
            inventory, plan, _requested(good), reviewer_kind="bot"
        )
    with pytest.raises(ValueError, match="fields do not match"):
        fixture_compiler.resolve_tool_access(
            inventory,
            plan,
            _requested({"name": "example"}),
            reviewer_kind="agent",
        )
    with pytest.raises(ValueError, match="unknown or duplicate"):
        fixture_compiler.resolve_tool_access(
            inventory,
            plan,
            _requested(good, good),
            reviewer_kind="agent",
        )
    with pytest.raises(ValueError, match="select real, mock, or none"):
        fixture_compiler.resolve_tool_access(
            inventory,
            plan,
            _requested({**good, "access": "invalid"}),
            reviewer_kind="agent",
        )
    with pytest.raises(ValueError, match="non-empty note"):
        fixture_compiler.resolve_tool_access(
            inventory,
            plan,
            _requested({**good, "note": "  "}),
            reviewer_kind="agent",
        )
    with pytest.raises(ValueError, match="supported adapter"):
        fixture_compiler.resolve_tool_access(
            inventory,
            plan,
            _requested({**good, "access": "mock", "adapter": "bad"}),
            reviewer_kind="agent",
        )
    with pytest.raises(ValueError, match="must not select a mock adapter"):
        fixture_compiler.resolve_tool_access(
            inventory,
            plan,
            _requested({**good, "adapter": "mcp"}),
            reviewer_kind="agent",
        )

    access = fixture_compiler.resolve_tool_access(
        inventory, plan, _requested(good), reviewer_kind="agent"
    )
    assert access["access_counts"] == {"none": 1}


def test_registration_list_ambiguity_and_mismatched_probe(monkeypatch):
    payload = {
        "mcpServers": [
            {"name": "example", "command": "one"},
            {"name": "example", "command": "two"},
        ]
    }
    assert mock_registration.registered_server(payload, "example") is None
    assert mock_registration.registered_server({"mcpServers": "invalid"}, "example") is None

    emitted = {
        "unrelated": True,
    }
    command = f"echo {shlex.quote(json.dumps(emitted))} > config.json"

    class Provider:
        def _build_register_mcp_servers_command(self):
            return command

    class Factory:
        @staticmethod
        def create_agent_from_config(config, logs_dir, mcp_servers):
            return Provider()

    class Config:
        @classmethod
        def model_validate(cls, value):
            return SimpleNamespace(**value)

    def fake_import(name: str):
        if name == "harbor.agents.factory":
            return SimpleNamespace(AgentFactory=Factory)
        if name == "harbor.models.trial.config":
            return SimpleNamespace(AgentConfig=Config)
        raise AssertionError(f"unexpected import: {name}")

    monkeypatch.setattr(mock_registration.importlib, "import_module", fake_import)
    result = mock_registration.probe_registration(
        "agent",
        [SimpleNamespace(name="example", command="one", args=[])],
    )
    assert result["status"] == "unverified"
    assert result["reason"] == "registration_encoding_unrecognized"

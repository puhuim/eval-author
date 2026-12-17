# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused edge-case tests for the standalone trace conversion skills."""

from __future__ import annotations

import argparse
import copy
import importlib
import importlib.util
import io
import json
import os
import sys
import types
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from uuid import UUID

import pytest

ROOT = Path(__file__).resolve().parents[1]
GYM_DIR = ROOT / "skills/gym-to-atif/scripts"
MLFLOW_DIR = ROOT / "skills/mlflow-to-atif/scripts"


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def gym(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(GYM_DIR))
    return _load_module(GYM_DIR / "gym_to_atif.py", "coverage_gym_to_atif")


@pytest.fixture
def mlflow(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(MLFLOW_DIR))
    return _load_module(MLFLOW_DIR / "convert_mlflow_to_atif.py", "coverage_convert_mlflow_to_atif")


def _atif_step(
    step_id: int = 1,
    *,
    source: str = "user",
    message: object = "Do the task.",
) -> dict[str, object]:
    return {"step_id": step_id, "source": source, "message": message}


def _atif(*, steps: list[dict[str, object]] | None = None, **extra: object) -> dict[str, object]:
    return {
        "schema_version": "ATIF-v1.7",
        "agent": {"name": "fixture-agent"},
        "steps": steps if steps is not None else [_atif_step()],
        **extra,
    }


def test_gym_message_and_trajectory_validation_boundaries(gym):
    with pytest.raises(gym.ConversionError, match="must be text or a list"):
        gym._validate_message(42, location="message")
    with pytest.raises(gym.ConversionError, match=r"\[0\] must be an object"):
        gym._validate_message(["text"], location="message")
    with pytest.raises(gym.ConversionError, match="not a supported"):
        gym._validate_message([{"type": "audio"}], location="message")

    with pytest.raises(gym.ConversionError, match="depth limit"):
        gym._validate_trajectory({}, depth=9)
    with pytest.raises(gym.ConversionError, match="must be an object"):
        gym._validate_trajectory([])
    with pytest.raises(gym.ConversionError, match="schema_version"):
        gym._validate_trajectory({**_atif(), "schema_version": "v1"})
    with pytest.raises(gym.ConversionError, match="agent.name"):
        gym._validate_trajectory({**_atif(), "agent": {"name": " "}})
    with pytest.raises(gym.ConversionError, match="steps must be a nonempty list"):
        gym._validate_trajectory({**_atif(), "steps": []})
    with pytest.raises(gym.ConversionError, match="steps\\[0\\] must be an object"):
        gym._validate_trajectory(_atif(steps=["bad"]))
    with pytest.raises(gym.ConversionError, match="step_id must be sequential"):
        gym._validate_trajectory(_atif(steps=[_atif_step(2)]))
    with pytest.raises(gym.ConversionError, match="source must be"):
        gym._validate_trajectory(_atif(steps=[_atif_step(source="tool")]))

    bad_calls = _atif()
    bad_calls["steps"][0]["tool_calls"] = "call"
    with pytest.raises(gym.ConversionError, match="tool_calls must be a list"):
        gym._validate_trajectory(bad_calls)
    bad_calls["steps"][0]["tool_calls"] = ["call"]
    with pytest.raises(gym.ConversionError, match="must be an object"):
        gym._validate_trajectory(bad_calls)
    bad_calls["steps"][0]["tool_calls"] = [{"tool_call_id": "duplicate"}, {"tool_call_id": "duplicate"}]
    with pytest.raises(gym.ConversionError, match="missing or duplicate"):
        gym._validate_trajectory(bad_calls)

    bad_observation = _atif()
    bad_observation["steps"][0]["observation"] = []
    with pytest.raises(gym.ConversionError, match="observation must be an object"):
        gym._validate_trajectory(bad_observation)
    bad_observation["steps"][0]["observation"] = {"results": "bad"}
    with pytest.raises(gym.ConversionError, match="observation.results must be a list"):
        gym._validate_trajectory(bad_observation)
    bad_observation["steps"][0]["observation"] = {"results": ["bad"]}
    with pytest.raises(gym.ConversionError, match="observation results must be objects"):
        gym._validate_trajectory(bad_observation)
    bad_observation["steps"][0]["observation"] = {"results": [{"source_call_id": "unknown"}]}
    with pytest.raises(gym.ConversionError, match="unknown tool call"):
        gym._validate_trajectory(bad_observation)

    bad_subagents = _atif()
    bad_subagents["subagent_trajectories"] = "bad"
    with pytest.raises(gym.ConversionError, match="subagent_trajectories must be a list"):
        gym._validate_trajectory(bad_subagents)
    image = {"type": "image", "source": {"media_type": "image/png", "path": "data:image/png;base64,AA=="}}
    child = _atif(steps=[_atif_step(message=[image])])
    parent = _atif(
        steps=[
            _atif_step(index + 1, message=[image] if index == 0 else "parent")
            for index in range(2)
        ]
    )
    parent["subagent_trajectories"] = [child]
    result = gym._validate_trajectory(parent)
    assert result["image_count"] == 2
    assert result["image_only_user_steps"] == [1, 1]
    with pytest.raises(gym.ConversionError, match="root user step"):
        gym._validate_trajectory(_atif(steps=[_atif_step(source="agent", message="Done.")]))


def test_gym_decode_and_source_boundaries(tmp_path: Path, gym, monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(gym.ConversionError, match="non-finite"):
        gym.decode('{"value": NaN}')
    with pytest.raises(gym.ConversionError, match="bounded UTF-8 JSON"):
        gym.decode("{")
    with pytest.raises(gym.ConversionError, match="explicitly supplied regular file"):
        gym.read_source(tmp_path)
    symlink = tmp_path / "link.json"
    symlink.symlink_to(tmp_path / "missing.json")
    with pytest.raises(gym.ConversionError, match="regular file"):
        gym.read_source(symlink)

    source = tmp_path / "source.json"
    source.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(gym, "MAX_SOURCE_BYTES", 1)
    with pytest.raises(gym.ConversionError, match="exceeds the raw-byte limit"):
        gym.read_source(source)
    source.write_text("", encoding="utf-8")
    with pytest.raises(gym.ConversionError, match="empty or exceeds"):
        gym.read_source(source)

    jsonl = tmp_path / "source.jsonl"
    jsonl.write_text("\n", encoding="utf-8")
    with pytest.raises(gym.ConversionError, match="--row must be positive"):
        gym.read_source(jsonl, row=0)
    with pytest.raises(gym.ConversionError, match="selected JSONL row does not exist"):
        gym.read_source(jsonl, row=2)
    jsonl.write_text("12345\n", encoding="utf-8")
    with pytest.raises(gym.ConversionError, match="JSONL record exceeds"):
        gym.read_source(jsonl, row=1)


def test_gym_envelope_projection_branch_coverage(gym):
    for bad in ([], {"response": {}}, {"object": "other"}, {"object": "response", "output": {}}):
        with pytest.raises(gym.ConversionError):
            gym.envelope(bad)
    assert gym._signature("plain") == "plain"

    projection = gym.Projection({"atif_conversion": {}}, "sha256:fixture")
    with pytest.raises(gym.ConversionError, match="image URL unavailable"):
        projection.image(None, "$.image")
    assert projection.serialized_parts("[{", "$.text") is None
    assert projection.serialized_parts('[{"type":"text","text":"x"}]', "$.text") is None
    with pytest.raises(gym.ConversionError, match="malformed serialized"):
        projection.serialized_parts(
            '[1,{"type":"image","source":{"media_type":"image/png","path":"media://x"}}]',
            "$.text",
        )
    text_parts = projection.serialized_parts(
        '[{"type":"text","text":"hello"},{"type":"image","source":{"media_type":"image/png","path":"media://x"}}]',
        "$.text",
    )
    assert text_parts == [
        {"type": "text", "text": "hello"},
        {"type": "image", "source": {"media_type": "image/png", "path": "media://x"}},
    ]
    for serialized in (
        '[{"type":"image","source":{"media_type":"application/pdf","path":"x"}}]',
        '[{"type":"image","source":{"media_type":"image/png","path":"x"}},{"type":"audio","source":{}}]',
    ):
        with pytest.raises(gym.ConversionError, match="serialized|unsupported"):
            projection.serialized_parts(serialized, "$.text")

    with pytest.raises(gym.ConversionError, match="unsupported message"):
        projection.content(42, "$.content")
    with pytest.raises(gym.ConversionError, match="must be an object"):
        projection.content(["text"], "$.content")
    with pytest.raises(gym.ConversionError, match="type must be text"):
        projection.content([{"type": {}}], "$.content")
    refused = projection.content([{"type": "refusal", "refusal": "no"}], "$.content")
    assert refused == [{"type": "text", "text": "no"}]
    with pytest.raises(gym.ConversionError, match="unsupported content part"):
        projection.content([{"type": "audio"}], "$.content")


def test_gym_projection_items_and_conversion_errors(gym, monkeypatch: pytest.MonkeyPatch):
    projection = gym.Projection({"object": "response", "output": []}, "sha256:fixture")
    with pytest.raises(gym.ConversionError, match="Gym item must be an object"):
        projection.item("bad", "$[0]")
    with pytest.raises(gym.ConversionError, match="Gym item type must be text"):
        projection.item({"type": 1}, "$[0]")
    with pytest.raises(gym.ConversionError, match="unsupported message role"):
        projection.item({"role": "tool"}, "$[0]")
    with pytest.raises(gym.ConversionError, match="invalid function call"):
        projection.item({"type": "function_call", "call_id": "c1", "name": "", "arguments": "{}"}, "$[0]")

    projection.item(
        {"type": "function_call", "call_id": "c1", "name": "read", "arguments": "{}"},
        "$[0]",
    )
    projection.item({"role": "assistant", "content": "intervening"}, "$[1]")
    projection.item({"type": "function_call_output", "call_id": "c1", "output": "result"}, "$[2]")
    assert "changes presentation order" in projection.uncertainties[-1]

    with pytest.raises(gym.ConversionError, match="unsupported reasoning summary"):
        projection.item({"type": "reasoning", "summary": [{"type": "other"}]}, "$[3]")
    with pytest.raises(gym.ConversionError, match="unsupported output scope"):
        projection.convert("invalid")

    record = {
        "object": "response",
        "response": {"output": [{"role": "user", "content": "hello"}]},
        "responses_create_params": {"input": 42},
    }
    with pytest.raises(gym.ConversionError, match="request.input"):
        gym.Projection(record, "sha256:x").convert("full")

    record["response"] = {"output": [{"role": "assistant", "content": "done"}]}
    record["responses_create_params"] = {"input": "hello", "instructions": 42}
    with pytest.raises(gym.ConversionError, match="instructions must be text"):
        gym.Projection(record, "sha256:x").convert()

    record["responses_create_params"] = {"input": "hello", "tools": ["not-object"]}
    with pytest.raises(gym.ConversionError, match="tool definitions"):
        gym.Projection(record, "sha256:x").convert()

    with pytest.raises(gym.ConversionError, match="metadata must be an object"):
        gym.normalize(json.dumps({"object": "response", "output": [], "atif_conversion": []}).encode())
    with pytest.raises(gym.ConversionError, match="metadata must be arrays"):
        gym.normalize(
            json.dumps(
                {
                    "object": "response",
                    "output": [],
                    "atif_conversion": {"trajectories": "bad"},
                }
            ).encode()
        )
    with pytest.raises(gym.ConversionError, match="supplied source ATIF must be an object"):
        gym.normalize(
            json.dumps(
                {
                    "object": "response",
                    "output": [],
                    "atif_conversion": {"trajectories": [{"session_id": "s1"}, {"session_id": "s2"}]},
                }
            ).encode(),
            json.dumps(["not-an-object"]).encode(),
        )

    multi_step = {
        "object": "response",
        "responses_create_params": {"input": "hello"},
        "output": [{"role": "assistant", "content": "done"}],
        "atif_conversion": {"trajectories": [{"session_id": "s1"}, {"session_id": "s2"}]},
    }
    source_atif = gym.encode(_atif(session_id="s1"))
    _, receipt = gym.normalize(json.dumps(multi_step).encode(), source_atif)
    assert any("multi-step Harbor run" in uncertainty for uncertainty in receipt["uncertainties"])

    record_for_size = {
        "response": {"output": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "done"}]},
        "responses_create_params": {"input": "hello"},
    }
    monkeypatch.setattr(gym, "MAX_ATIF_BYTES", 1)
    with pytest.raises(gym.ConversionError, match="canonical byte limit"):
        gym.normalize(json.dumps(record_for_size).encode())

    monkeypatch.setattr(gym, "MAX_ATIF_BYTES", 25 * 1024 * 1024)
    monkeypatch.setattr(gym, "_validate_trajectory", lambda payload: (_ for _ in ()).throw(ValueError("bad")))
    with pytest.raises(gym.ConversionError, match="structural validation failed"):
        gym.normalize(json.dumps(record_for_size).encode())


def test_gym_write_output_rolls_back_partial_staging(tmp_path: Path, gym, monkeypatch: pytest.MonkeyPatch):
    output = tmp_path / "output"
    real_open = Path.open

    def fail_on_trace(path: Path, mode: str = "r", *args, **kwargs):
        if path.name == "trace.atif.json":
            raise OSError("disk full")
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_on_trace)
    with pytest.raises(OSError, match="disk full"):
        gym.write_output(output, b"{}", b"{}", {})
    assert not output.exists()


def test_trace_intel_loaders_reject_empty_normalized_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(GYM_DIR))
    gym_loader = _load_module(GYM_DIR / "load_gym_trace.py", "coverage_load_gym_trace")
    mlflow_loader = _load_module(MLFLOW_DIR / "load_mlflow_trace.py", "coverage_load_mlflow_trace")
    distribution = types.SimpleNamespace(
        version="0.1",
        read_text=lambda _name: json.dumps({"vcs_info": {"commit_id": gym_loader.REVISION}}),
    )
    monkeypatch.setattr(gym_loader.importlib.metadata, "distribution", lambda _name: distribution)
    monkeypatch.setattr(mlflow_loader.importlib.metadata, "distribution", lambda _name: distribution)

    class EmptyLoader:
        def __init__(self, _config):
            pass

        def load(self):
            return []

        def describe(self):
            return {
                "continuation_token_present": False,
                "truncated": False,
                "unresolved_parent_count": 0,
            }

    source = tmp_path / "input.json"
    source.write_text("{}", encoding="utf-8")
    fake_gym = types.SimpleNamespace(GymTraceConfig=lambda **kwargs: kwargs, GymTraceLoader=EmptyLoader)
    fake_mlflow = types.SimpleNamespace(
        MLflowFileTraceConfig=lambda **kwargs: kwargs,
        MLflowFileTraceLoader=EmptyLoader,
    )
    monkeypatch.setitem(sys.modules, "trace_ingest.loaders.gym", fake_gym)
    monkeypatch.setitem(sys.modules, "trace_ingest.loaders.mlflow", fake_mlflow)

    gym_output = tmp_path / "gym-out"
    with pytest.raises(ValueError, match="expected one normalized rollout"):
        gym_loader.load(source, gym_output)
    assert not gym_output.exists()

    mlflow_output = tmp_path / "mlflow-out"
    with pytest.raises(ValueError, match="export has no traces"):
        mlflow_loader.load(source, mlflow_output, 1)
    assert not mlflow_output.exists()


class _ExampleEnum(Enum):
    VALUE = {"nested": "value"}


class _ModelDump:
    def model_dump(self, *, mode: str):
        assert mode == "json"
        return {"model": True}


class _ToDict:
    def to_dict(self):
        return {"dict": True}


class _WithVars:
    def __init__(self):
        self.answer = 42


def test_mlflow_jsonable_and_small_helpers(mlflow):
    fixed_datetime = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    fixed_uuid = UUID("12345678-1234-5678-1234-567812345678")
    assert mlflow._jsonable(
        {
            "dt": fixed_datetime,
            "uuid": fixed_uuid,
            "enum": _ExampleEnum.VALUE,
            "set": {"b", "a"},
            "model": _ModelDump(),
            "dict": _ToDict(),
            "vars": _WithVars(),
        }
    ) == {
        "dt": "2026-01-02T03:04:05+00:00",
        "uuid": str(fixed_uuid),
        "enum": {"nested": "value"},
        "set": ["a", "b"],
        "model": {"model": True},
        "dict": {"dict": True},
        "vars": {"answer": 42},
    }
    with pytest.raises(TypeError, match="Cannot serialize object"):
        mlflow._jsonable(object())
    with pytest.raises(ValueError, match="must be an object"):
        mlflow._object([], "fixture")

    assert mlflow._normalize_event_times(
        {"events": [], "start_time_unix_nano": 2, "end_time_unix_nano": 1}
    ) == 0
    assert mlflow._normalize_event_times(
        {
            "events": ["bad", {"time_unix_nano": True}],
            "start_time_unix_nano": 1,
            "end_time_unix_nano": 2,
        }
    ) == 0

    with pytest.raises(argparse.ArgumentTypeError, match="invalid ISO-8601"):
        mlflow._parse_bound("not-a-time")
    with pytest.raises(argparse.ArgumentTypeError, match="UTC offset"):
        mlflow._parse_bound("2026-01-01T00:00:00")
    assert mlflow._parse_bound("2026-01-01T00:00:00Z") == datetime(2026, 1, 1, tzinfo=timezone.utc)

    assert mlflow._input({}) is None
    assert mlflow._message_text("plain") == "plain"
    assert mlflow._message_text({"choices": [{"message": {"content": "choice-content"}}]}) == "choice-content"
    assert mlflow._message_text({"choices": [{"text": "choice-text"}]}) == "choice-text"
    assert mlflow._message_text({"other": 1}) == '{"other": 1}'
    assert mlflow._message_records({"messages": [{"role": "user", "content": "hi"}]}) == [
        {"role": "user", "content": "hi"}
    ]

    assert mlflow._positive_int(True) is None
    assert mlflow._positive_int("bad") is None
    assert mlflow._number(False) is None
    assert mlflow._number("bad") is None


def test_mlflow_input_steps_and_metrics(mlflow):
    timestamp = "2026-01-01T00:00:00+00:00"
    messages = [
        {"role": "assistant", "content": "prior"},
        {"role": "developer", "message": "rules"},
        {"source": "tool", "text": "system fallback"},
        {"role": "user", "content": "question"},
    ]
    steps = mlflow._input_steps(messages, timestamp=timestamp)
    assert [step["source"] for step in steps] == ["agent", "system", "system", "user"]
    assert steps[0]["is_copied_context"] is True
    assert steps[-1]["is_copied_context"] is False
    assert steps[-1]["extra"]["mlflow_to_atif"]["canonical_role"] == "human_instruction"

    with pytest.raises(ValueError, match="do not contain a user message"):
        mlflow._input_steps([{"role": "assistant", "content": "done"}], timestamp=timestamp)

    metrics = mlflow._metrics(
        {
            "mlflow.chat.tokenUsage": json.dumps(
                {
                    "input_tokens": 12,
                    "output_tokens": 4,
                    "cached_tokens": 2,
                }
            ),
            "gen_ai.usage.cost": 0.25,
        }
    )
    assert metrics == {
        "prompt_tokens": 12,
        "completion_tokens": 4,
        "cached_tokens": 2,
        "cost_usd": 0.25,
    }
    assert mlflow._metrics({"mlflow.chat.tokenUsage": "{}"}) is None
    assert mlflow._model_name({"mlflow.llm.model": "fixture-model"}) == "fixture-model"
    assert mlflow._model_name({}) is None


def test_mlflow_agent_step_and_trace_io_helpers(mlflow):
    span = {
        "span_id": "root",
        "trace_id": "tr-fixture",
        "parent_span_id": None,
        "name": "model",
        "start_time_unix_nano": 1_000_000_000,
        "status": {"code": "OK"},
    }
    attributes = {
        "mlflow.spanType": "LLM",
        "mlflow.spanOutputs": "answer",
        "mlflow.llm.model": "fixture-model",
        "mlflow.chat.tokenUsage": json.dumps({"input_tokens": 2, "output_tokens": 1}),
    }
    step = mlflow._agent_step(span, attributes, "LLM")
    assert step["llm_call_count"] == 1
    assert step["model_name"] == "fixture-model"
    assert step["metrics"] == {"prompt_tokens": 2, "completion_tokens": 1}

    generic = mlflow._agent_step(span, {"mlflow.spanType": "AGENT"}, "AGENT")
    assert "llm_call_count" not in generic

    info = {"trace_metadata": {"outputs": '{"answer":"metadata"}', "inputs": "metadata question"}}
    assert mlflow._trace_input(info, {}) == "metadata question"
    assert mlflow._trace_output(info, {}) == {"answer": "metadata"}
    assert mlflow._trace_output({"response_preview": "preview"}, {}) == "preview"
    assert mlflow._has_trace_input(0) is True

    with pytest.raises(ValueError, match="requires span_id"):
        mlflow._require_span_fields({"start_time_unix_nano": 1}, trace_index=0, span_index=0)
    with pytest.raises(ValueError, match="requires start_time_unix_nano"):
        mlflow._require_span_fields({"span_id": "s"}, trace_index=0, span_index=0)
    with pytest.raises(ValueError, match="does not contain a root span"):
        mlflow._validate_span_graph([], trace_index=0)

    final_metrics = mlflow._final_metrics(
        [
            {"metrics": {"prompt_tokens": 2, "completion_tokens": 1, "cached_tokens": 1, "cost_usd": 0.5}},
        ]
    )
    assert final_metrics == {
        "total_steps": 1,
        "total_prompt_tokens": 2,
        "total_completion_tokens": 1,
        "total_cached_tokens": 1,
        "total_cost_usd": 0.5,
    }


def _minimal_mlflow_trace() -> dict:
    return {
        "info": {
            "trace_id": "tr-fixture",
            "trace_metadata": {"mlflow.traceInputs": "Solve the task."},
        },
        "data": {
            "spans": [
                {
                    "trace_id": "tr-fixture",
                    "span_id": "root",
                    "parent_span_id": None,
                    "name": "root",
                    "start_time_unix_nano": 1_000_000_000,
                    "end_time_unix_nano": 2_000_000_000,
                    "attributes": {"mlflow.spanType": "AGENT"},
                }
            ]
        },
    }


def test_mlflow_convert_trace_validation_and_loss_codes(mlflow):
    with pytest.raises(ValueError, match="data.spans must be an array"):
        mlflow.convert_trace(
            {"info": {"trace_id": "tr-x"}, "data": {"spans": "bad"}},
            trace_index=0,
            agent_name="a",
            agent_version="1",
        )
    with pytest.raises(ValueError, match="does not contain spans"):
        mlflow.convert_trace(
            {"info": {"trace_id": "tr-x"}, "data": {"spans": []}},
            trace_index=0,
            agent_name="a",
            agent_version="1",
        )

    duplicate_ids = _minimal_mlflow_trace()
    duplicate_ids["data"]["spans"].append(copy.deepcopy(duplicate_ids["data"]["spans"][0]))
    with pytest.raises(ValueError, match="duplicate span IDs"):
        mlflow.convert_trace(duplicate_ids, trace_index=0, agent_name="a", agent_version="1")

    multiple_trace_ids = _minimal_mlflow_trace()
    child = copy.deepcopy(multiple_trace_ids["data"]["spans"][0])
    child.update({"span_id": "child", "parent_span_id": "root", "trace_id": "tr-other"})
    multiple_trace_ids["data"]["spans"].append(child)
    with pytest.raises(ValueError, match="different trace IDs"):
        mlflow.convert_trace(multiple_trace_ids, trace_index=0, agent_name="a", agent_version="1")

    missing_id = _minimal_mlflow_trace()
    missing_id["info"]["trace_id"] = ""
    missing_id["data"]["spans"][0]["trace_id"] = ""
    with pytest.raises(ValueError, match="requires trace_id"):
        mlflow.convert_trace(missing_id, trace_index=0, agent_name="a", agent_version="1")

    mixed = _minimal_mlflow_trace()
    root = mixed["data"]["spans"][0]
    second_root = copy.deepcopy(root)
    second_root["span_id"] = "root-2"
    second_root["attributes"] = {"mlflow.spanType": "LLM", "mlflow.llm.model": "only-model"}
    unknown = copy.deepcopy(root)
    unknown["span_id"] = "unknown"
    unknown["attributes"] = {"mlflow.spanType": "CUSTOM"}
    mixed["data"]["spans"].extend([second_root, unknown])

    trajectory = mlflow.convert_trace(mixed, trace_index=0, agent_name="a", agent_version="1")
    assert trajectory["agent"] == {"name": "a", "version": "1", "model_name": "only-model"}
    assert "multiple_root_spans_linearized" in trajectory["extra"]["mlflow_to_atif"]["loss_codes"]
    assert "unknown_span_type_not_emitted_as_step" in trajectory["extra"]["mlflow_to_atif"]["loss_codes"]
    assert any(step["source"] == "agent" for step in trajectory["steps"])


def test_mlflow_convert_export_shapes_and_duplicate_ids(mlflow):
    trace = _minimal_mlflow_trace()
    (converted,) = mlflow.convert_export([trace], agent_name="a", agent_version="1")
    assert converted["trajectory_id"] == "tr-fixture"
    with pytest.raises(ValueError, match="must be one trace"):
        mlflow.convert_export(42, agent_name="a", agent_version="1")
    with pytest.raises(ValueError, match="does not contain traces"):
        mlflow.convert_export([], agent_name="a", agent_version="1")
    with pytest.raises(ValueError, match="duplicate trace IDs"):
        mlflow.convert_export([trace, copy.deepcopy(trace)], agent_name="a", agent_version="1")


def test_mlflow_cli_helpers_transport_fetch_and_validation(
    tmp_path: Path,
    mlflow,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(mlflow.sys, "stdin", io.StringIO('{"traces":[]}'))
    assert mlflow._load_input(Path("-")) == {"traces": []}

    assert mlflow._validate_mlflow_transport(None) is None
    with pytest.raises(ValueError, match="tracking URI is invalid"):
        mlflow._validate_mlflow_transport("http://[::1")
    with pytest.raises(ValueError, match="HTTPS MLflow tracking URI requires a hostname"):
        mlflow._validate_mlflow_transport("https://")
    with pytest.raises(ValueError, match="HTTP MLflow tracking URI requires a loopback hostname"):
        mlflow._validate_mlflow_transport("http://")

    monkeypatch.delenv("MLFLOW_ALLOW_HTTP_REDIRECTS", raising=False)
    monkeypatch.setattr(mlflow.importlib.util, "find_spec", lambda _name: None)
    args = argparse.Namespace(
        tracking_uri=None,
        experiment_id="1",
        since=datetime(2026, 1, 1, tzinfo=timezone.utc),
        until=datetime(2026, 1, 2, tzinfo=timezone.utc),
    )
    with pytest.raises(RuntimeError, match="requires MLflow"):
        mlflow._fetch_mlflow(args)
    assert "MLFLOW_ALLOW_HTTP_REDIRECTS" not in os.environ

    with pytest.raises(ValueError, match="unsupported ATIF version"):
        mlflow._validate_structure({"schema_version": "bad", "steps": []})
    with pytest.raises(ValueError, match="without steps"):
        mlflow._validate_structure({"schema_version": mlflow.SCHEMA_VERSION, "steps": []})
    with pytest.raises(ValueError, match="non-sequential"):
        mlflow._validate_structure(
            {"schema_version": mlflow.SCHEMA_VERSION, "steps": [{"step_id": 2}]}
        )
    with pytest.raises(ValueError, match="unknown tool call"):
        mlflow._validate_structure(
            {
                "schema_version": mlflow.SCHEMA_VERSION,
                "steps": [
                    {
                        "step_id": 1,
                        "observation": {"results": [{"source_call_id": "missing"}]},
                    }
                ],
            }
        )

    monkeypatch.setattr(mlflow.importlib.util, "find_spec", lambda _name: None)
    with pytest.raises(RuntimeError, match="requires Harbor"):
        mlflow._validate_with_harbor([])

    parser = mlflow.build_parser()
    with pytest.raises(SystemExit):
        mlflow._validate_args(
            parser,
            argparse.Namespace(input=None, experiment_id=None, since=None, until=None),
        )
    with pytest.raises(SystemExit):
        mlflow._validate_args(
            parser,
            argparse.Namespace(
                input=None,
                experiment_id="1",
                since=datetime(2026, 1, 2, tzinfo=timezone.utc),
                until=datetime(2026, 1, 1, tzinfo=timezone.utc),
            ),
        )
    with pytest.raises(SystemExit):
        mlflow._validate_args(
            parser,
            argparse.Namespace(
                input=tmp_path / "input.json",
                experiment_id="1",
                since=None,
                until=None,
            ),
        )


def test_mlflow_output_directory_and_staging_edge_cases(
    tmp_path: Path,
    mlflow,
    monkeypatch: pytest.MonkeyPatch,
):
    trajectory = {"trajectory_id": "tr-fixture", "steps": []}
    not_dir = tmp_path / "file"
    not_dir.write_text("content", encoding="utf-8")
    real_mkdir = Path.mkdir
    monkeypatch.setattr(Path, "mkdir", lambda self, *args, **kwargs: None if self == not_dir else real_mkdir(self, *args, **kwargs))
    with pytest.raises(NotADirectoryError):
        mlflow._write_trajectories([trajectory], output_dir=not_dir, overwrite=False)
    monkeypatch.undo()

    insecure = tmp_path / "insecure"
    insecure.mkdir(mode=0o755)
    insecure.chmod(0o755)
    if os.name == "posix":
        with pytest.raises(PermissionError, match="must not be accessible"):
            mlflow._write_trajectories([trajectory], output_dir=insecure, overwrite=False)

    output = tmp_path / "output"
    monkeypatch.setattr(mlflow, "_safe_filename", lambda _trace_id: "same.atif.json")
    with pytest.raises(ValueError, match="duplicate ATIF output paths"):
        mlflow._write_trajectories(
            [trajectory, {"trajectory_id": "different"}],
            output_dir=output,
            overwrite=False,
        )
    assert output.is_dir()
    assert list(output.iterdir()) == []

    monkeypatch.undo()
    monkeypatch.setattr(mlflow.json, "dump", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        mlflow._write_trajectories([trajectory], output_dir=output, overwrite=False)
    assert output.is_dir()
    assert list(output.iterdir()) == []

    monkeypatch.undo()
    output = tmp_path / "overwrite"
    mlflow._write_trajectories([trajectory], output_dir=output, overwrite=False)
    target = output / mlflow._safe_filename("tr-fixture")
    target.write_text("old", encoding="utf-8")
    mlflow._write_trajectories([trajectory], output_dir=output, overwrite=True)
    assert json.loads(target.read_text(encoding="utf-8"))["trajectory_id"] == "tr-fixture"

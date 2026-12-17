# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Coverage tests for trace-environment validation and boundary failures."""

from __future__ import annotations

import argparse
import copy
import importlib.util
import io
import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "skills/eval-author-trace-environment/scripts/trace_environment.py"

_SPEC = importlib.util.spec_from_file_location("trace_environment_coverage_tests", SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
te = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(te)

_DEFAULT_TASK_TOML = """schema_version = "1.1"

[verifier]
environment_mode = "separate"
network_mode = "no-network"

[verifier.environment]
network_mode = "no-network"

[environment]
network_mode = "no-network"
"""

_DEFAULT_TASK_README = """# Repair fixture

## Difficulty explanation

The task requires identifying and repairing an invalid local fixture.

## Environment and software requirements

The task uses the tools installed by its container image.

## Ground-truth provenance

The expected state is derived from the retained trace evidence.

## Solution explanation

The reference solution replaces the invalid fixture with the required state.

## Verification explanation

The test checks the resulting fixture state without inspecting implementation details.

## Relevant experience

The reviewer confirmed that this fixture accurately represents the recorded workflow.
"""

_DEFAULT_TEST_SH = """#!/usr/bin/env bash
status=FAIL
if test -f /workspace/repaired; then status=PASS; fi
printf 'fixture-repaired\\t%s\\n' "$status" >> /logs/verifier/results
"""


def _ns(**kwargs: Any) -> argparse.Namespace:
    return argparse.Namespace(**kwargs)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _minimal_atif() -> dict[str, Any]:
    return {
        "schema_version": "ATIF-v1.7",
        "session_id": "s",
        "agent": {"name": "agent"},
        "steps": [{"step_id": 1, "source": "user", "message": "hello"}],
    }


def _trace_with_tool(tool_name: str = "lookup", *, unresolved: bool = False) -> dict[str, Any]:
    call: dict[str, Any] = {"tool_call_id": "call-1", "arguments": {"q": "x"}}
    if not unresolved:
        call["function_name"] = tool_name
    return {
        "schema_version": "ATIF-v1.7",
        "session_id": "s",
        "agent": {
            "name": "agent",
            "tool_definitions": [{"name": tool_name, "inputSchema": {"type": "object"}}],
        },
        "steps": [
            {"step_id": 1, "source": "user", "message": "hello"},
            {
                "step_id": 2,
                "source": "agent",
                "message": "",
                "tool_calls": [call],
                "observation": {"results": [{"source_call_id": "call-1", "content": "ok"}]},
            },
        ],
    }


def _init_task(tmp_path: Path, name: str = "task-one", *, root: Path | None = None) -> Path:
    if root is None:
        root = tmp_path / ".eval-author" / "trace-environments"
    result = te._init(_ns(root=root, task_id=name))
    return Path(result["task_dir"])


def _prepared_task(
    tmp_path: Path,
    name: str = "task-one",
    *,
    trace: dict[str, Any] | None = None,
    root: Path | None = None,
    review: bool = False,
) -> Path:
    task_dir = _init_task(tmp_path, name, root=root)
    source = tmp_path / f"{name}-source.atif.json"
    _write_json(source, trace if trace is not None else _minimal_atif())
    te._prepare(_ns(task_dir=task_dir, atif=source, source_kind="atif"))
    if review:
        te._review_privacy(_ns(task_dir=task_dir, reviewer_kind="agent", note="Reviewed the safe ATIF."))
    return task_dir


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _tool_call_task(
    tmp_path: Path,
    name: str = "tool-task",
    *,
    access: str | None = None,
    adapter: str | None = None,
    unresolved: bool = False,
    review: bool = False,
) -> Path:
    task_dir = _prepared_task(
        tmp_path,
        name,
        trace=_trace_with_tool(unresolved=unresolved),
        review=review,
    )
    te._inventory_tool_calls(_ns(task_dir=task_dir))
    te._plan_tool_call_access(_ns(task_dir=task_dir, schema_overrides=None))
    if access is not None:
        inventory = _read_json(task_dir / "private/tool-call-inventory.json")
        tool = inventory["tools"][0]
        decisions = {
            "schema": te.DECISIONS_SCHEMA,
            "decisions": [
                {
                    "tool_id": tool["tool_id"],
                    "name": tool["name"],
                    "access": access,
                    "adapter": adapter,
                    "note": "Reviewed tool access.",
                }
            ],
        }
        decisions_path = tmp_path / f"{name}-decisions.json"
        _write_json(decisions_path, decisions)
        te._resolve_tool_call_access(
            _ns(
                task_dir=task_dir,
                decisions=decisions_path,
                reviewer_kind="agent",
            )
        )
    return task_dir


def _make_valid_task_tree(
    task_dir: Path,
    *,
    toml_text: str | None = None,
    readme: str | None = None,
    test_sh: str | None = None,
    dockerfile: str | None = "FROM scratch\n",
) -> Path:
    task = task_dir / "task"
    (task / "environment").mkdir(parents=True, exist_ok=True)
    (task / "tests").mkdir(parents=True, exist_ok=True)
    (task / "solution").mkdir(parents=True, exist_ok=True)
    (task / "README.md").write_text(readme if readme is not None else _DEFAULT_TASK_README, encoding="utf-8")
    (task / "task.toml").write_text(toml_text if toml_text is not None else _DEFAULT_TASK_TOML, encoding="utf-8")
    (task / "instruction.md").write_text("Repair the fixture.\n", encoding="utf-8")
    (task / "tests/test.sh").write_text(test_sh if test_sh is not None else _DEFAULT_TEST_SH, encoding="utf-8")
    (task / "solution/solve.sh").write_text("#!/bin/sh\ntouch repaired\n", encoding="utf-8")
    if dockerfile is not None:
        (task / "environment/Dockerfile").write_text(dockerfile, encoding="utf-8")
    return task


def _valid_ground_truth() -> dict[str, Any]:
    return {
        "availability": "absent",
        "use": "none",
        "artifacts": [],
        "absence_reason": "No reference artifact was recorded.",
    }


def _ground_truth_artifact(task_dir: Path) -> dict[str, Any]:
    ground_truth = task_dir / "private" / "ground-truth"
    ground_truth.mkdir(parents=True, exist_ok=True)
    artifact = ground_truth / "reference.txt"
    artifact.write_bytes(b"reference")
    if os.name == "posix":
        artifact.chmod(0o600)
    return {
        "kind": "fixture",
        "path": "private/ground-truth/reference.txt",
        "sha256": te._sha256(b"reference"),
        "provenance": {
            "kind": "atif_step",
            "step_ids": [1],
            "uri": None,
            "revision": None,
            "source_id": None,
        },
        "notes": "Recorded reference artifact.",
    }


def _valid_software_requirement() -> dict[str, Any]:
    return {
        "name": "pkg",
        "category": "library",
        "required": True,
        "version": None,
        "license": "open_source",
        "availability": "available",
        "redistributable": True,
        "provenance": {
            "kind": "external",
            "step_ids": [],
            "uri": "https://example.test/pkg",
            "revision": None,
            "source_id": None,
        },
        "notes": "Available in the task image.",
    }


def _valid_candidate(status: str = "candidate") -> dict[str, Any]:
    if status == "candidate":
        return {
            "schema": te.CANDIDATE_SCHEMA,
            "status": "candidate",
            "decision_basis": "safe_atif_only",
            "instruction": "Repair the fixture.",
            "requirements": [{"description": "The fixture passes.", "evidence_steps": [1]}],
            "verification_mode": "execution",
            "evidence_steps": [1],
            "uncertainties": [],
            "reason_codes": [],
            "ground_truth": _valid_ground_truth(),
            "software_requirements": [],
        }
    return {
        "schema": te.CANDIDATE_SCHEMA,
        "status": "no_candidate",
        "decision_basis": "safe_atif_only",
        "instruction": None,
        "requirements": [],
        "verification_mode": None,
        "evidence_steps": [1],
        "uncertainties": ["The outcome is not present in the safe ATIF."],
        "reason_codes": ["missing_outcome"],
        "ground_truth": _valid_ground_truth(),
        "software_requirements": [],
    }


def _finalized_task(
    tmp_path: Path,
    name: str,
    *,
    status: str = "candidate",
    human_reviewed: bool = True,
    root: Path | None = None,
) -> Path:
    task_dir = _prepared_task(tmp_path, name, root=root, review=True)
    if status == "candidate":
        _make_valid_task_tree(task_dir)
        te._record_reproducibility(_ns(task_dir=task_dir))
    _write_json(task_dir / "candidate.json", _valid_candidate(status))
    te._finalize(
        _ns(
            task_dir=task_dir,
            status=status,
            human_reviewed=human_reviewed,
            worked_well=[],
            did_not_work=[],
            reason=[],
        )
    )
    return task_dir


def test_write_bytes_once_unlinks_on_stream_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "private.bin"
    real_fdopen = os.fdopen

    class FailingStream:
        def __init__(self, descriptor: int, mode: str, *args: Any, **kwargs: Any) -> None:
            self._stream = real_fdopen(descriptor, mode, *args, **kwargs)

        def __enter__(self) -> FailingStream:
            self._stream.__enter__()
            return self

        def __exit__(self, *exc: Any) -> Any:
            return self._stream.__exit__(*exc)

        def write(self, data: bytes) -> int:
            raise RuntimeError("disk write failed")

    monkeypatch.setattr(te.os, "fdopen", FailingStream)
    with pytest.raises(RuntimeError, match="disk write failed"):
        te._write_bytes_once(target, b"payload")
    assert not target.exists()


def test_json_loader_and_summary_contract_errors(tmp_path: Path) -> None:
    small = tmp_path / "small.json"
    small.write_text("{}", encoding="utf-8")
    with pytest.raises(te.ContractError, match="exceeds"):
        te._load_json(small, label="sample", max_bytes=1)

    invalid = tmp_path / "invalid.json"
    invalid.write_bytes(b"\xff")
    with pytest.raises(te.ContractError, match="could not read sample"):
        te._load_json(invalid, label="sample")

    array = tmp_path / "array.json"
    array.write_text("[]", encoding="utf-8")
    with pytest.raises(te.ContractError, match="must contain one JSON object"):
        te._load_object(array, label="sample")

    task_dir = _init_task(tmp_path, "summary-task")
    base = _read_json(task_dir / "summary.json")
    privacy = {
        "path": "safe/privacy.json",
        "audit_path": "private/privacy-audit.json",
        "deterministic_redactions": {},
        "images_omitted": 0,
        "contextual_review_required": True,
        "contextual_review_complete": False,
        "reviewer_kind": None,
        "blocking_reasons": [],
    }
    mutations = [
        (lambda value: value.__setitem__("schema", "wrong"), "summary.schema"),
        (lambda value: value.__setitem__("task_id", "other-task"), "task_id does not match"),
        (lambda value: value.__setitem__("worked_well", [1]), "summary.worked_well"),
        (lambda value: value.__setitem__("privacy", privacy), "privacy data requires prepared source"),
    ]
    for mutate, message in mutations:
        summary = copy.deepcopy(base)
        mutate(summary)
        _write_json(task_dir / "summary.json", summary)
        with pytest.raises(te.ContractError, match=message):
            te._load_summary(task_dir)


def test_task_directory_and_init_errors(tmp_path: Path) -> None:
    with pytest.raises(te.ContractError, match="regular directory"):
        te._ensure_task_dir(tmp_path / "missing-task")

    invalid_name = tmp_path / "Bad_Name"
    invalid_name.mkdir()
    with pytest.raises(te.ContractError, match="lowercase kebab-case"):
        te._ensure_task_dir(invalid_name)

    root = tmp_path / ".eval-author" / "trace-environments"
    _init_task(tmp_path, "duplicate-task", root=root)
    with pytest.raises(te.ContractError, match="already exists"):
        te._init(_ns(root=root, task_id="duplicate-task"))


def test_validate_message_and_trajectory_contract_errors() -> None:
    for message, message_pattern in (
        (123, "must be text"),
        ([1], "must be an object"),
        ([{"type": "audio"}], "not a supported"),
    ):
        with pytest.raises(te.ContractError, match=message_pattern):
            te._validate_message(message, location="msg")

    with pytest.raises(te.ContractError, match="depth limit"):
        te._validate_trajectory({}, depth=9)
    with pytest.raises(te.ContractError, match="must be an object"):
        te._validate_trajectory([])
    with pytest.raises(te.ContractError, match="schema_version"):
        te._validate_trajectory({"schema_version": "bad", "agent": {"name": "a"}, "steps": []})
    with pytest.raises(te.ContractError, match="agent.name"):
        te._validate_trajectory({"schema_version": "ATIF-v1.7", "agent": {}, "steps": []})
    with pytest.raises(te.ContractError, match="steps must be a nonempty list"):
        te._validate_trajectory({"schema_version": "ATIF-v1.7", "agent": {"name": "a"}, "steps": []})

    mutations = [
        (lambda value: value.__setitem__("steps", [1]), "must be an object"),
        (lambda value: value["steps"][0].__setitem__("step_id", 2), "step_id must be sequential"),
        (lambda value: value["steps"][0].__setitem__("source", "tool"), "source must be"),
        (lambda value: value["steps"][0].__setitem__("tool_calls", {"x": 1}), "tool_calls must be a list"),
        (lambda value: value["steps"][0].__setitem__("tool_calls", [1]), r"tool_calls\[0\] must be an object"),
        (lambda value: value["steps"][0].__setitem__("tool_calls", [{}]), "missing or duplicate tool_call_id"),
        (lambda value: value["steps"][0].__setitem__("observation", {"results": "bad"}), "results must be a list"),
        (lambda value: value["steps"][0].__setitem__("observation", {"results": [1]}), "results must be objects"),
        (
            lambda value: value["steps"][0].__setitem__(
                "observation", {"results": [{"source_call_id": "missing", "content": "x"}]}
            ),
            "unknown tool call",
        ),
        (
            lambda value: value.__setitem__("subagent_trajectories", 1),
            "subagent_trajectories must be a list",
        ),
        (lambda value: value["steps"][0].__setitem__("source", "agent"), "at least one root user step"),
    ]
    for mutate, message in mutations:
        payload = _minimal_atif()
        mutate(payload)
        with pytest.raises(te.ContractError, match=message):
            te._validate_trajectory(payload)


def test_redaction_helpers_skip_invalid_or_empty_values() -> None:
    counts: dict[str, int] = {}
    assert te._redact_ipv4("999.999.999.999", counts) == "999.999.999.999"
    assert counts == {}
    assert te._redact_phone("2026-12-17", counts) == "2026-12-17"
    assert te._redact_phone("1------2", counts) == "1------2"
    assert counts == {}
    assert te._scrub({"api_key": "secret"}, counts) == {"api_key": "<redacted:secret>"}
    assert te._scrub({"api_key": ""}, counts) == {"api_key": ""}
    assert counts["secret_field"] == 1


def test_parse_repair_stringified_images_and_normalization_errors() -> None:
    with pytest.raises(te.ContractError, match="ATIF root must be a JSON object"):
        te._parse_or_repair("[]")
    with pytest.raises(te.ContractError, match="not attributable"):
        te._parse_or_repair("{broken")

    payload = {
        "steps": [
            {
                "observation": {
                    "results": [
                        {"content": 'prefix {"type": "image" broken'},
                        7,
                    ]
                }
            }
        ]
    }
    counts = te._bound_stringified_images(payload)
    assert counts["count"] == 0

    zeros = {
        "count": 0,
        "omitted_encoded_characters": 0,
        "metadata_field_count": 0,
        "metadata_omitted_characters": 0,
    }
    normalization_cases = [
        ({"extra": []}, "extra field must be an object"),
        ({"extra": {"normalization": []}}, "normalization field must be an object"),
        ({"extra": {"normalization": {"uncertainties": "bad"}}}, "uncertainties must be a string list"),
        ({"extra": {"normalization": {"losses": [1]}}}, "losses must be a string list"),
    ]
    for bad_payload, message in normalization_cases:
        with pytest.raises(te.ContractError, match=message):
            te._record_normalization(bad_payload, "sha256:source", [], zeros)


def test_prepare_rejects_bad_sources_and_cleans_up_failed_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    valid_source = tmp_path / "valid.atif.json"
    _write_json(valid_source, _minimal_atif())

    missing_task = _init_task(tmp_path, "missing-source")
    with pytest.raises(te.ContractError, match="regular file"):
        te._prepare(_ns(task_dir=missing_task, atif=tmp_path / "missing.json", source_kind="atif"))

    invalid_source = tmp_path / "invalid.atif.json"
    invalid_source.write_bytes(b"\xff")
    utf8_task = _init_task(tmp_path, "invalid-utf8")
    with pytest.raises(te.ContractError, match="UTF-8"):
        te._prepare(_ns(task_dir=utf8_task, atif=invalid_source, source_kind="atif"))

    oversized_task = _init_task(tmp_path, "oversized-source")
    with monkeypatch.context() as patch:
        patch.setattr(te, "MAX_RAW_SOURCE_BYTES", 1)
        with pytest.raises(te.ContractError, match="raw-source limit"):
            te._prepare(_ns(task_dir=oversized_task, atif=valid_source, source_kind="atif"))

    existing_task = _init_task(tmp_path, "existing-artifact")
    (existing_task / "private/source.atif.json").write_text("{}", encoding="utf-8")
    with pytest.raises(te.ContractError, match="refusing to replace"):
        te._prepare(_ns(task_dir=existing_task, atif=valid_source, source_kind="atif"))

    prepared_task = _prepared_task(tmp_path, "already-prepared", trace=_minimal_atif())
    with pytest.raises(te.ContractError, match="already has prepared source"):
        te._prepare(_ns(task_dir=prepared_task, atif=valid_source, source_kind="atif"))

    canonical_task = _init_task(tmp_path, "canonical-too-large")
    with monkeypatch.context() as patch:
        patch.setattr(te, "MAX_CANONICAL_BYTES", 1)
        with pytest.raises(te.ContractError, match="canonical ATIF exceeds"):
            te._prepare(_ns(task_dir=canonical_task, atif=valid_source, source_kind="atif"))

    measure_task = _prepared_task(tmp_path, "measure-safe", trace=_minimal_atif())
    canonical_size = _read_json(measure_task / "summary.json")["source"]["canonical_size_bytes"]
    safe_task = _init_task(tmp_path, "safe-too-large")
    with monkeypatch.context() as patch:
        patch.setattr(te, "MAX_CANONICAL_BYTES", canonical_size)
        with pytest.raises(te.ContractError, match="safe ATIF exceeds"):
            te._prepare(_ns(task_dir=safe_task, atif=valid_source, source_kind="atif"))

    cleanup_task = _init_task(tmp_path, "cleanup-task")
    with monkeypatch.context() as patch:
        patch.setattr(te, "_write_json", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("summary failed")))
        with pytest.raises(RuntimeError, match="summary failed"):
            te._prepare(_ns(task_dir=cleanup_task, atif=valid_source, source_kind="atif"))
    for relative in (
        "private/source.atif.json",
        "private/canonical.atif.json",
        "safe/trace.atif.json",
        "safe/privacy.json",
        "private/privacy-audit.json",
    ):
        assert not (cleanup_task / relative).exists()


def test_string_list_and_privacy_review_errors(tmp_path: Path) -> None:
    with pytest.raises(te.ContractError, match="list of nonempty strings"):
        te._string_list({"items": [""]}, "items")
    with pytest.raises(te.ContractError, match="must not be empty"):
        te._string_list({"items": []}, "items", nonempty=True)

    unprepared = _init_task(tmp_path, "unprepared")
    with pytest.raises(te.ContractError, match="prepare ATIF evidence"):
        te._review_privacy(_ns(task_dir=unprepared, reviewer_kind="agent", note="Reviewed."))

    task_dir = _prepared_task(tmp_path, "privacy-task")
    audit_path = task_dir / "private/privacy-audit.json"
    report_path = task_dir / "safe/privacy.json"
    audit_raw = audit_path.read_text(encoding="utf-8")
    report_raw = report_path.read_text(encoding="utf-8")

    audit = json.loads(audit_raw)
    audit["safe_sha256"] = "sha256:" + "0" * 64
    _write_json(audit_path, audit)
    with pytest.raises(te.ContractError, match="does not match the current safe ATIF"):
        te._review_privacy(_ns(task_dir=task_dir, reviewer_kind="agent", note="Reviewed."))

    audit = json.loads(audit_raw)
    audit["review"] = {"bad": True}
    _write_json(audit_path, audit)
    with pytest.raises(te.ContractError, match="review fields do not match"):
        te._review_privacy(_ns(task_dir=task_dir, reviewer_kind="agent", note="Reviewed."))

    _write_json(audit_path, json.loads(audit_raw))
    _write_json(report_path, {})
    with pytest.raises(te.ContractError, match="privacy report fields do not match"):
        te._review_privacy(_ns(task_dir=task_dir, reviewer_kind="agent", note="Reviewed."))

    _write_json(report_path, json.loads(report_raw))
    te._review_privacy(_ns(task_dir=task_dir, reviewer_kind="agent", note="Reviewed."))
    with pytest.raises(te.ContractError, match="already been recorded"):
        te._review_privacy(_ns(task_dir=task_dir, reviewer_kind="agent", note="Reviewed."))


def test_tool_call_source_inventory_and_plan_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fresh = _init_task(tmp_path, "no-source")
    with pytest.raises(te.ContractError, match="prepare safe ATIF evidence"):
        te._tool_call_source(fresh)

    task_dir = _prepared_task(tmp_path, "source-task", trace=_trace_with_tool())
    safe_path = task_dir / "safe/trace.atif.json"
    summary_path = task_dir / "summary.json"
    summary = _read_json(summary_path)
    safe_path.write_text('{"changed": true}', encoding="utf-8")

    with pytest.raises(te.ContractError, match="digest does not match"):
        te._tool_call_source(task_dir)

    safe_path.write_bytes(b"\xff")
    summary["source"]["safe_sha256"] = te._sha256(b"\xff")
    summary["source"]["safe_size_bytes"] = 1
    _write_json(summary_path, summary)
    with pytest.raises(te.ContractError, match="could not read safe ATIF"):
        te._tool_call_source(task_dir)

    safe_path.write_bytes(b"[]")
    summary["source"]["safe_sha256"] = te._sha256(b"[]")
    summary["source"]["safe_size_bytes"] = 2
    _write_json(summary_path, summary)
    with pytest.raises(te.ContractError, match="contain one JSON object"):
        te._tool_call_source(task_dir)

    real_stat = Path.stat
    real_open = Path.open

    def fake_stat(path: Path, *args: Any, **kwargs: Any) -> os.stat_result:
        if path == safe_path:
            return SimpleNamespace(st_size=1, st_mode=real_stat(path).st_mode)
        return real_stat(path, *args, **kwargs)

    def fake_open(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path == safe_path:
            return io.BytesIO(b"xx")
        return real_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(te, "MAX_CANONICAL_BYTES", 1)
        patch.setattr(Path, "stat", fake_stat)
        patch.setattr(Path, "open", fake_open)
        with pytest.raises(te.ContractError, match="safe ATIF exceeds"):
            te._tool_call_source(task_dir)

    _write_json(task_dir / "private/tool-call-inventory.json", {"schema": "wrong"})
    task_with_source = _prepared_task(tmp_path, "inventory-mismatch", trace=_trace_with_tool())
    _write_json(task_with_source / "private/tool-call-inventory.json", {"schema": "wrong"})
    with pytest.raises(te.ContractError, match="differs from the current safe ATIF"):
        te._current_tool_call_inventory_file(task_with_source)

    plan_exists_task = _tool_call_task(tmp_path, "plan-exists")
    (plan_exists_task / "private/tool-call-plan.json").write_text("{}", encoding="utf-8")
    with pytest.raises(te.ContractError, match="refusing to replace existing tool-call-plan"):
        te._plan_tool_call_access(_ns(task_dir=plan_exists_task, schema_overrides=None))

    overrides_exist_task = _tool_call_task(tmp_path, "overrides-exists")
    (overrides_exist_task / "private/tool-call-plan.json").unlink()
    (overrides_exist_task / "private/tool-schema-overrides.json").write_text("{}", encoding="utf-8")
    with pytest.raises(te.ContractError, match="refusing to replace existing tool-schema-overrides"):
        te._plan_tool_call_access(_ns(task_dir=overrides_exist_task, schema_overrides=None))

    invalid_override_task = _tool_call_task(tmp_path, "invalid-override")
    (invalid_override_task / "private/tool-call-plan.json").unlink()
    invalid_overrides = tmp_path / "invalid-overrides.json"
    _write_json(invalid_overrides, {})
    with pytest.raises(te.ContractError, match="schema overrides must be reviewed"):
        te._plan_tool_call_access(_ns(task_dir=invalid_override_task, schema_overrides=invalid_overrides))

    current_plan_task = _tool_call_task(tmp_path, "bad-current-plan")
    _write_json(current_plan_task / "private/tool-call-plan.json", {})
    _write_json(current_plan_task / "private/tool-schema-overrides.json", {})
    with pytest.raises(te.ContractError, match="schema overrides must be reviewed"):
        te._current_tool_call_plan(current_plan_task)

    access_exists_task = _tool_call_task(tmp_path, "access-exists")
    (access_exists_task / "private/tool-access.json").write_text("{}", encoding="utf-8")
    with pytest.raises(te.ContractError, match="refusing to replace existing tool-access"):
        te._resolve_tool_call_access(
            _ns(
                task_dir=access_exists_task,
                decisions=tmp_path / "unused.json",
                reviewer_kind="agent",
            )
        )


def test_current_tool_access_contract_errors(tmp_path: Path) -> None:
    task_dir = _tool_call_task(tmp_path, "access-errors", access="none")
    access_path = task_dir / "private/tool-access.json"
    valid = _read_json(access_path)

    invalid_reviewer = copy.deepcopy(valid)
    invalid_reviewer["reviewer_kind"] = 123
    _write_json(access_path, invalid_reviewer)
    with pytest.raises(te.ContractError, match="reviewer_kind must be agent or human"):
        te._current_tool_access(task_dir)

    invalid_decisions = copy.deepcopy(valid)
    invalid_decisions["decisions"] = []
    _write_json(access_path, invalid_decisions)
    with pytest.raises(te.ContractError, match="tool-access.json is invalid"):
        te._current_tool_access(task_dir)

    changed = copy.deepcopy(valid)
    changed["extra"] = True
    _write_json(access_path, changed)
    with pytest.raises(te.ContractError, match="differs from the current tool-call plan"):
        te._current_tool_access(task_dir)


def test_generated_fixture_file_and_mock_generation_errors(tmp_path: Path) -> None:
    fixture_dir = tmp_path / "fixtures"
    (fixture_dir / "subdirectory").mkdir(parents=True)
    assert te._generated_fixture_files(fixture_dir, tmp_path) == []
    (fixture_dir / "link").symlink_to(fixture_dir / "subdirectory")
    with pytest.raises(te.ContractError, match="must not contain symlinks"):
        te._generated_fixture_files(fixture_dir, tmp_path)

    none_task = _tool_call_task(tmp_path, "no-mock-calls", access="none", review=True)
    with pytest.raises(te.ContractError, match="select no mock tool calls"):
        te._generate_mock_tool_calls(_ns(task_dir=none_task))

    existing_task = _tool_call_task(tmp_path, "existing-mock", access="mock", adapter="mcp", review=True)
    (existing_task / "task/environment/tool-call-fixtures").mkdir(parents=True)
    with pytest.raises(te.ContractError, match="refusing to replace existing generated mock"):
        te._generate_mock_tool_calls(_ns(task_dir=existing_task))


def test_tool_call_pipeline_consistency_errors(tmp_path: Path) -> None:
    unresolved = _prepared_task(tmp_path, "unresolved", trace=_trace_with_tool(unresolved=True))
    with pytest.raises(te.ContractError, match="unresolved tool calls"):
        te._validate_tool_call_pipeline(unresolved, require_decisions=True)

    missing_inventory = _init_task(tmp_path, "missing-inventory")
    (missing_inventory / "private/tool-call-plan.json").write_text("{}", encoding="utf-8")
    with pytest.raises(te.ContractError, match="require private/tool-call-inventory.json"):
        te._validate_tool_call_pipeline(missing_inventory)

    missing_plan = _tool_call_task(tmp_path, "missing-plan")
    (missing_plan / "private/tool-call-plan.json").unlink()
    (missing_plan / "private/tool-access.json").write_text("{}", encoding="utf-8")
    with pytest.raises(te.ContractError, match="require private/tool-call-plan.json"):
        te._validate_tool_call_pipeline(missing_plan)

    missing_access = _tool_call_task(tmp_path, "missing-access")
    (missing_access / "private/tool-call-generation.json").write_text("{}", encoding="utf-8")
    with pytest.raises(te.ContractError, match="require private/tool-access.json"):
        te._validate_tool_call_pipeline(missing_access)

    no_mock = _tool_call_task(tmp_path, "no-mock", access="none")
    (no_mock / "private/tool-call-generation.json").write_text("{}", encoding="utf-8")
    with pytest.raises(te.ContractError, match="at least one mock access decision"):
        te._validate_tool_call_pipeline(no_mock)

    receipt_only = _tool_call_task(tmp_path, "receipt-only", access="mock", adapter="mcp")
    (receipt_only / "private/tool-call-generation.json").write_text("{}", encoding="utf-8")
    with pytest.raises(te.ContractError, match="directory and receipt must exist together"):
        te._validate_tool_call_pipeline(receipt_only)

    bad_receipt = _tool_call_task(tmp_path, "bad-receipt", access="mock", adapter="mcp")
    (bad_receipt / "private/tool-call-generation.json").write_text("{}", encoding="utf-8")
    (bad_receipt / "task/environment/tool-call-fixtures").mkdir(parents=True)
    with pytest.raises(te.ContractError, match="receipt fields do not match"):
        te._validate_tool_call_pipeline(bad_receipt)

    generated = _tool_call_task(tmp_path, "generated", access="mock", adapter="mcp", review=True)
    te._generate_mock_tool_calls(_ns(task_dir=generated))
    fixture_dir = generated / "task/environment/tool-call-fixtures"
    fixtures_path = fixture_dir / "call-fixtures.json"
    original_fixtures = fixtures_path.read_text(encoding="utf-8")
    _write_json(fixtures_path, {})
    with pytest.raises(te.ContractError, match="generated call fixtures differ"):
        te._validate_tool_call_pipeline(generated)

    _write_json(fixtures_path, json.loads(original_fixtures))
    receipt_path = generated / "private/tool-call-generation.json"
    receipt = _read_json(receipt_path)
    receipt["files"] = []
    _write_json(receipt_path, receipt)
    with pytest.raises(te.ContractError, match="receipt differs from the generated task files"):
        te._validate_tool_call_pipeline(generated)


def test_mock_tool_call_integration_contract_errors(tmp_path: Path) -> None:
    task_dir = _tool_call_task(tmp_path, "mock-integration", access="mock", adapter="mcp")
    with pytest.raises(te.ContractError, match="exactly one trace-tool-call-replay"):
        te._validate_mock_tool_call_integration(task_dir, {"environment": {"mcp_servers": []}})
    config = {
        "environment": {
            "mcp_servers": [
                {
                    "name": "trace-tool-call-replay",
                    "transport": "http",
                    "command": "/opt/tool-call-fixtures/launch-replay.sh",
                    "args": [],
                }
            ]
        }
    }
    with pytest.raises(te.ContractError, match="differs from the generated integration contract"):
        te._validate_mock_tool_call_integration(task_dir, config)


def test_evidence_provenance_requirements_and_candidate_contract_errors(tmp_path: Path) -> None:
    for invalid_steps in ([], [1, 1], [True], ["1"]):
        with pytest.raises(te.ContractError, match="nonempty list of unique integer"):
            te._evidence_steps(invalid_steps, {1}, label="candidate.evidence_steps")

    provenance_cases = [
        ({}, "fields do not match"),
        (
            {"kind": "atif_step", "step_ids": [1], "uri": "https://x.test", "revision": None, "source_id": None},
            "must not include external identifiers",
        ),
        (
            {"kind": "external", "step_ids": [1], "uri": "https://x.test", "revision": None, "source_id": None},
            "step_ids must be empty",
        ),
        (
            {"kind": "external", "step_ids": [], "uri": " ", "revision": None, "source_id": None},
            "uri must be null or nonempty text",
        ),
        (
            {"kind": "external", "step_ids": [], "uri": None, "revision": None, "source_id": None},
            "needs a URI, revision, or source ID",
        ),
        (
            {"kind": "other", "step_ids": [], "uri": None, "revision": None, "source_id": None},
            "kind must be atif_step or external",
        ),
    ]
    for provenance, message in provenance_cases:
        with pytest.raises(te.ContractError, match=message):
            te._validate_provenance(provenance, {1}, label="artifact.provenance")

    for requirements, message in (
        ("bad", "requirements must be a list"),
        ([{}], r"requirements\[0\] fields do not match"),
        ([{"description": " ", "evidence_steps": [1]}], "description must be nonempty"),
    ):
        with pytest.raises(te.ContractError, match=message):
            te._validate_requirements(requirements, {1})

    task_dir = tmp_path / "candidate-errors"
    task_dir.mkdir()

    def fail_candidate(payload: dict[str, Any], status: str, message: str) -> None:
        _write_json(task_dir / "candidate.json", payload)
        with pytest.raises(te.ContractError, match=message):
            te._validate_candidate(task_dir, status, {1})

    candidate = _valid_candidate()
    candidate["schema"] = "wrong"
    fail_candidate(candidate, "candidate", "candidate.schema")

    candidate = _valid_candidate()
    candidate["status"] = "no_candidate"
    fail_candidate(candidate, "candidate", "candidate status does not match")

    candidate = _valid_candidate()
    candidate["decision_basis"] = "unsafe"
    fail_candidate(candidate, "candidate", "decision_basis must be safe_atif_only")

    candidate = _valid_candidate()
    candidate["instruction"] = " "
    fail_candidate(candidate, "candidate", "instruction must be nonempty")

    candidate = _valid_candidate()
    candidate["requirements"] = []
    fail_candidate(candidate, "candidate", "requirements must not be empty")

    candidate = _valid_candidate()
    candidate["verification_mode"] = "static"
    fail_candidate(candidate, "candidate", "only deterministic execution candidates")

    no_candidate = _valid_candidate("no_candidate")
    no_candidate["instruction"] = "Do something."
    fail_candidate(no_candidate, "no_candidate", "instruction and verification_mode to null")

    no_candidate = _valid_candidate("no_candidate")
    no_candidate["requirements"] = [{"description": "Unexpected.", "evidence_steps": [1]}]
    fail_candidate(no_candidate, "no_candidate", "requirements to an empty list")


def test_ground_truth_contract_errors(tmp_path: Path) -> None:
    task_dir = tmp_path / "ground-truth-task"
    task_dir.mkdir()
    artifact = _ground_truth_artifact(task_dir)
    absent = _valid_ground_truth()
    available = {
        "availability": "available",
        "use": "verification",
        "artifacts": [artifact],
        "absence_reason": None,
    }
    cases = [
        ([], "ground_truth fields do not match"),
        ({**absent, "artifacts": "bad"}, "artifacts must be a list"),
        ({**absent, "absence_reason": " "}, "absence_reason must be null or nonempty text"),
        ({"availability": "available", "use": "verification", "artifacts": [], "absence_reason": None}, "name at least one"),
        ({"availability": "absent", "use": "none", "artifacts": [], "absence_reason": None}, "needs no artifacts"),
        ({**available, "absence_reason": "extra"}, "available ground truth must set absence_reason"),
        ({"availability": "partial", "use": "verification", "artifacts": [artifact], "absence_reason": None}, "partial ground truth"),
        ({"availability": "absent", "use": "verification", "artifacts": [], "absence_reason": "missing"}, "must set use to none"),
        ({**available, "use": "none"}, "must declare comparison_only or verification"),
        ({**available, "artifacts": [{}]}, "artifacts\\[0\\] fields do not match"),
        ({**available, "artifacts": [{**artifact, "kind": "unknown"}]}, "kind is not recognized"),
        ({**available, "artifacts": [{**artifact, "path": "private/other.txt"}]}, "must stay under"),
        (
            {**available, "artifacts": [{**artifact, "path": "private/ground-truth/missing.txt"}]},
            "retained regular file",
        ),
        ({**available, "artifacts": [{**artifact, "sha256": "bad"}]}, "must be a SHA-256 digest"),
        ({**available, "artifacts": [{**artifact, "notes": " "}]}, "notes must be nonempty"),
    ]
    reference = task_dir / "private/ground-truth/reference.txt"
    for value, message in cases:
        reference.write_bytes(b"reference")
        if os.name == "posix":
            reference.chmod(0o600)
        with pytest.raises(te.ContractError, match=message):
            te._validate_ground_truth(task_dir, value, {1})

    reference.write_bytes(b"reference")
    if os.name == "posix":
        reference.chmod(0o644)
        with pytest.raises(te.ContractError, match="not owner-private"):
            te._validate_ground_truth(task_dir, available, {1})


def test_software_requirements_contract_errors() -> None:
    base = _valid_software_requirement()
    cases = [
        ("bad", "software_requirements must be a list"),
        ([{}], r"software_requirements\[0\] fields do not match"),
        ([base, {**base, "name": "PKG"}], "name must be nonempty and unique"),
        ([{**base, "required": "yes"}], "required must be a boolean"),
        ([{**base, "version": ""}], "version must be null or nonempty text"),
        ([{**base, "redistributable": "yes"}], "redistributable must be true, false, or null"),
        ([{**base, "notes": " "}], "notes must be nonempty text"),
    ]
    for value, message in cases:
        with pytest.raises(te.ContractError, match=message):
            te._validate_software_requirements(value, {1})


def test_task_tree_and_configured_image_errors(tmp_path: Path) -> None:
    with pytest.raises(te.ContractError, match="task must be a regular directory"):
        te._task_tree_info(tmp_path / "missing-root")

    fifo_root = tmp_path / "fifo-root"
    fifo_root.mkdir()
    os.mkfifo(fifo_root / "pipe")
    with pytest.raises(te.ContractError, match="unsupported entry"):
        te._task_tree_info(fifo_root)

    with pytest.raises(te.ContractError, match="not a Harbor image field"):
        te._configured_images({"environment": {"image": "x"}, "verifier": {"environment": {}}})
    with pytest.raises(te.ContractError, match="docker_image must be nonempty"):
        te._configured_images({"environment": {"docker_image": " "}, "verifier": {"environment": {}}})


def test_dockerfile_inventory_errors(tmp_path: Path) -> None:
    task_dir = tmp_path / "dockerfile-task"
    dockerfile = task_dir / "task/environment/Dockerfile"
    dockerfile.parent.mkdir(parents=True)
    dockerfile.write_bytes(b"\xff")
    with pytest.raises(te.ContractError, match="must be UTF-8 text"):
        te._dockerfile_images(task_dir)

    cases = [
        ("# syntax=foo bar\nFROM scratch\n", "invalid syntax directive"),
        ("# escape=\\\nFROM scratch\n", None),
        ('FROM "unterminated\n', "cannot inventory Dockerfile line"),
        ("FROM --platform=linux/amd64\n", "invalid FROM instruction"),
        ("COPY --from stage /a /b\n", None),
        ("FROM AS\n", "invalid stage alias"),
        ("FROM scratch \\\n", "unfinished continuation"),
    ]
    for text, message in cases:
        dockerfile.write_text(text, encoding="utf-8")
        if message is None:
            assert isinstance(te._dockerfile_images(task_dir), list)
        else:
            with pytest.raises(te.ContractError, match=message):
                te._dockerfile_images(task_dir)


def test_contamination_reproducibility_and_task_validation_errors(tmp_path: Path) -> None:
    task_dir = tmp_path / "repro-task"
    make_toml = '[metadata]\nsource_commit = "abc123"\n\n' + _DEFAULT_TASK_TOML
    _make_valid_task_tree(task_dir, toml_text=make_toml)
    leak = task_dir / "task/environment/leak.txt"
    leak.write_text("-----BEGIN PRIVATE KEY-----\n", encoding="utf-8")

    findings, scanned = te._contamination_findings(task_dir)
    assert scanned >= 1
    assert any(finding["code"] == "private_key_material" for finding in findings)

    report = te._derive_reproducibility(task_dir)
    assert report["source_revision"] == "abc123"
    assert report["contamination"]["passed"] is False
    _write_json(task_dir / "reproducibility.json", report)
    with pytest.raises(te.ContractError, match="private_key_material"):
        te._validate_reproducibility(task_dir)

    existing = tmp_path / "existing-repro"
    existing.mkdir()
    (existing / "reproducibility.json").write_text("{}", encoding="utf-8")
    with pytest.raises(te.ContractError, match="refusing to replace existing reproducibility"):
        te._record_reproducibility(_ns(task_dir=existing))


def test_validate_task_contract_errors(tmp_path: Path) -> None:
    def validate(task_dir: Path, message: str) -> None:
        with pytest.raises(te.ContractError, match=message):
            te._validate_task(task_dir)

    invalid_utf8 = tmp_path / "invalid-readme"
    _make_valid_task_tree(invalid_utf8)
    (invalid_utf8 / "task/README.md").write_bytes(b"\xff")
    validate(invalid_utf8, "README.md must be UTF-8 text")

    no_title = tmp_path / "no-title"
    _make_valid_task_tree(no_title, readme=_DEFAULT_TASK_README.replace("# Repair fixture", "Repair fixture"))
    validate(no_title, "level-one title")

    bad_toml = tmp_path / "bad-toml"
    _make_valid_task_tree(bad_toml, toml_text="[verifier\n")
    validate(bad_toml, "valid UTF-8 TOML")

    no_verifier = tmp_path / "no-verifier"
    _make_valid_task_tree(no_verifier, toml_text='[environment]\nnetwork_mode = "no-network"\n')
    validate(no_verifier, r"\[verifier\] table")

    bad_verifier_network = (
        '[verifier]\nenvironment_mode = "separate"\nnetwork_mode = "bridge"\n\n'
        '[verifier.environment]\nnetwork_mode = "no-network"\n\n'
        '[environment]\nnetwork_mode = "no-network"\n'
    )
    verifier_network = tmp_path / "verifier-network"
    _make_valid_task_tree(verifier_network, toml_text=bad_verifier_network)
    validate(verifier_network, r"\[verifier\].network_mode")

    step_cases = [
        ('steps = "bad"\n\n' + _DEFAULT_TASK_TOML, "steps must be an array of tables"),
        ('steps = ["bad"]\n\n' + _DEFAULT_TASK_TOML, "step 1 must be a table"),
        (
            'steps = [{environment = {network_mode = "bridge"}}]\n\n' + _DEFAULT_TASK_TOML,
            "step 1 agent environment network_mode must be no-network",
        ),
        (
            'steps = [{verifier = "bad"}]\n\n' + _DEFAULT_TASK_TOML,
            "step 1 verifier must be a table",
        ),
        (
            'steps = [{verifier = {network_mode = "bridge"}}]\n\n' + _DEFAULT_TASK_TOML,
            "step 1 verifier network_mode must be no-network",
        ),
    ]
    for index, (toml_text, message) in enumerate(step_cases):
        step_dir = tmp_path / f"step-case-{index}"
        _make_valid_task_tree(step_dir, toml_text=toml_text)
        validate(step_dir, message)


def test_grammar_and_task_issue_errors(tmp_path: Path) -> None:
    issues, advisories = te._check_grammar_issues(tmp_path / "missing-test")
    assert issues == [] and advisories == []

    invalid = tmp_path / "invalid-test"
    test_path = invalid / "task/tests/test.sh"
    test_path.parent.mkdir(parents=True)
    test_path.write_bytes(b"\xff")
    issues, _ = te._check_grammar_issues(invalid)
    assert issues[0]["code"] == "test_not_utf8"

    grammar_task = tmp_path / "grammar-task"
    test_path = grammar_task / "task/tests/test.sh"
    test_path.parent.mkdir(parents=True)
    test_path.write_text(
        "#!/usr/bin/env bash\n"
        "echo /logs/verifier/results\n"
        "printf 'dup\\tPASS\\n' >> /logs/verifier/results\n"
        "printf 'dup\\tFAIL\\n' >> /logs/verifier/results\n"
        'assert "/this/is/a/very/long/path/value"\n',
        encoding="utf-8",
    )
    issues, _ = te._check_grammar_issues(grammar_task)
    assert "duplicate_check_id" in {issue["code"] for issue in issues}

    issues, advisories = te._validate_task_issues(tmp_path / "missing-task-tree")
    assert issues[0]["code"] == "missing_task_tree"

    missing_environment = tmp_path / "missing-environment"
    (missing_environment / "task").mkdir(parents=True)
    issues, _ = te._validate_task_issues(missing_environment)
    assert any(issue["code"] == "missing_required_directory" for issue in issues)


def test_job_check_rows_errors(tmp_path: Path) -> None:
    ambiguous = tmp_path / "ambiguous-job"
    for name in ("task__one", "task__two"):
        path = ambiguous / name / "verifier/results"
        path.parent.mkdir(parents=True)
        path.write_text("check\tPASS\n", encoding="utf-8")
    with pytest.raises(te.ContractError, match="ambiguous verifier results"):
        te._job_check_rows(ambiguous)

    invalid_utf8 = tmp_path / "utf8-job"
    path = invalid_utf8 / "task__one/verifier/results"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"\xff")
    with pytest.raises(te.ContractError, match="must be UTF-8 text"):
        te._job_check_rows(invalid_utf8)

    malformed = tmp_path / "malformed-job"
    path = malformed / "task__one/verifier/results"
    path.parent.mkdir(parents=True)
    path.write_text("\nnot-a-row\n", encoding="utf-8")
    with pytest.raises(te.ContractError, match="malformed check row"):
        te._job_check_rows(malformed)

    blank = tmp_path / "blank-job"
    path = blank / "task__one/verifier/results"
    path.parent.mkdir(parents=True)
    path.write_text("\n \n", encoding="utf-8")
    with pytest.raises(te.ContractError, match="contains no check rows"):
        te._job_check_rows(blank)


def test_probe_ledger_and_execution_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ledger_task = tmp_path / "probe-ledger"
    probe_path = te._probes_path(ledger_task)
    _write_json(probe_path, {"schema": "wrong", "entries": []})
    with pytest.raises(te.ContractError, match="probe ledger fields"):
        te._load_probes(ledger_task)
    _write_json(probe_path, {"schema": te.PROBE_SCHEMA, "entries": "bad"})
    with pytest.raises(te.ContractError, match="entries must be a list"):
        te._load_probes(ledger_task)

    budget_task = tmp_path / "probe-budget"
    digest = "sha256:" + "0" * 64
    _write_json(
        te._probes_path(budget_task),
        {
            "schema": te.PROBE_SCHEMA,
            "entries": [
                {"arm": "nop", "task_tree_sha256": digest},
                {"arm": "nop", "task_tree_sha256": digest},
            ],
        },
    )
    with pytest.raises(te.ContractError, match="probe budget exhausted"):
        te._record_probe(budget_task, "nop", digest, budget_task / "job", 0, None)

    invalid_task = tmp_path / "probe-invalid"
    invalid_task.mkdir()
    with pytest.raises(te.ContractError, match="fix validate-task issues before probing"):
        te._probe(_ns(task_dir=invalid_task, arm="nop", results_from=None))

    no_harbor_task = tmp_path / "probe-no-harbor"
    _make_valid_task_tree(no_harbor_task)
    monkeypatch.setattr(te.shutil, "which", lambda name: None)
    result = te._probe(_ns(task_dir=no_harbor_task, arm="nop", results_from=None))
    assert result["status"] == "not_run"

    success_task = tmp_path / "probe-success"
    _make_valid_task_tree(success_task)
    job_dir = success_task / "private/probes/jobs/probe-nop-1"

    def fake_job_result(task_dir: Path, value: str | Path, *, arm: str) -> tuple[Path, Path, dict[str, Any]]:
        return job_dir, job_dir / "task__one/result.json", {"verifier_result": {"rewards": {"reward": 0}}}

    monkeypatch.setattr(te.shutil, "which", lambda name: "/usr/bin/harbor")
    monkeypatch.setattr(te.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0, stderr=""))
    monkeypatch.setattr(te, "_job_result", fake_job_result)
    result = te._probe(_ns(task_dir=success_task, arm="nop", results_from=None))
    assert result["status"] == "recorded"

    failed_task = tmp_path / "probe-failed"
    _make_valid_task_tree(failed_task)
    monkeypatch.setattr(
        te.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=2, stderr="harbor failed"),
    )
    with pytest.raises(te.ContractError, match="harbor probe run failed"):
        te._probe(_ns(task_dir=failed_task, arm="nop", results_from=None))


def _write_repair_receipt(
    task_dir: Path,
    file_index: int,
    *,
    receipt_index: int | None = None,
    superseded: dict[str, Any] | None = None,
) -> Path:
    path = task_dir / "private/repairs" / f"repair-{file_index}.json"
    _write_json(
        path,
        {
            "schema": te.REPAIR_SCHEMA,
            "index": file_index if receipt_index is None else receipt_index,
            "reason_code": "verifier_defect",
            "note": "Repaired the verifier.",
            "superseded": {} if superseded is None else superseded,
        },
    )
    return path


def test_repair_ledger_and_record_repair_errors(tmp_path: Path) -> None:
    unexpected = tmp_path / "repair-unexpected"
    (unexpected / "private/repairs").mkdir(parents=True)
    (unexpected / "private/repairs/repair-bad.json").write_text("{}", encoding="utf-8")
    with pytest.raises(te.ContractError, match="unexpected file in repair ledger"):
        te._repairs(unexpected)

    bad_fields = tmp_path / "repair-fields"
    (bad_fields / "private/repairs").mkdir(parents=True)
    (bad_fields / "private/repairs/repair-1.json").write_text("{}", encoding="utf-8")
    with pytest.raises(te.ContractError, match="repair receipt fields"):
        te._repairs(bad_fields)

    noncontiguous = tmp_path / "repair-noncontiguous"
    _write_repair_receipt(noncontiguous, 2)
    with pytest.raises(te.ContractError, match="contiguous from 1"):
        te._repairs(noncontiguous)

    mismatched = tmp_path / "repair-mismatched"
    _write_repair_receipt(mismatched, 1)
    _write_repair_receipt(mismatched, 2, receipt_index=3)
    with pytest.raises(te.ContractError, match="does not match its file name"):
        te._repairs(mismatched)

    undeclared = tmp_path / "repair-undeclared"
    _write_repair_receipt(
        undeclared,
        1,
        superseded={"validation.json": None, "reproducibility.json": None},
    )
    archived = undeclared / "private/repairs/repair-1/validation.json"
    archived.parent.mkdir(parents=True)
    archived.write_text("{}", encoding="utf-8")
    with pytest.raises(te.ContractError, match="archives an undeclared validation.json"):
        te._repairs(undeclared)

    declared_none = tmp_path / "repair-declared-none"
    _write_repair_receipt(
        declared_none,
        1,
        superseded={"validation.json": None, "reproducibility.json": None},
    )
    assert len(te._repairs(declared_none)) == 1

    invalid_reason = _init_task(tmp_path, "repair-invalid-reason")
    with pytest.raises(te.ContractError, match="reason code must be one of"):
        te._record_repair(_ns(task_dir=invalid_reason, reason_code="bad", note="valid note"))

    short_other = _init_task(tmp_path, "repair-other-note")
    with pytest.raises(te.ContractError, match="requires a concrete note"):
        te._record_repair(_ns(task_dir=short_other, reason_code="other", note="short"))

    blank_note = _init_task(tmp_path, "repair-blank-note")
    with pytest.raises(te.ContractError, match="repair note must be nonempty"):
        te._record_repair(_ns(task_dir=blank_note, reason_code="verifier_defect", note=" "))

    partial_task = _init_task(tmp_path, "repair-partial")
    (partial_task / "reproducibility.json").write_text('{"passed": false}', encoding="utf-8")
    result = te._record_repair(
        _ns(task_dir=partial_task, reason_code="verifier_defect", note="Repair the verifier defect.")
    )
    assert result["repair"] == 1
    receipt = _read_json(partial_task / "private/repairs/repair-1.json")
    assert receipt["superseded"]["validation.json"] is None
    assert not (partial_task / "reproducibility.json").exists()
    assert (partial_task / "private/repairs/repair-1/reproducibility.json").is_file()


def test_job_result_harbor_checksum_and_runtime_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    task_dir = tmp_path / "job-dir-task"
    task_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    link = task_dir / "link"
    link.symlink_to(outside)

    with pytest.raises(te.ContractError, match="must not be a symlink"):
        te._job_result(task_dir, link, arm="nop")
    with pytest.raises(te.ContractError, match="must stay inside the task workspace"):
        te._job_result(task_dir, outside, arm="nop")
    with pytest.raises(te.ContractError, match="does not exist as a regular directory"):
        te._job_result(task_dir, task_dir / "missing", arm="nop")

    empty_job = task_dir / "empty-job"
    empty_job.mkdir()
    with pytest.raises(te.ContractError, match="exactly one task__\\*/result.json"):
        te._job_result(task_dir, empty_job, arm="nop")

    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "harbor.models.task.task", None)
        with pytest.raises(te.ContractError, match="proof commands require Harbor"):
            te._harbor_task_checksum(task_dir)

    class BrokenTask:
        def __init__(self, path: Path) -> None:
            raise ValueError("invalid task")

    fake_module = types.ModuleType("harbor.models.task.task")
    fake_module.Task = BrokenTask
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "harbor.models.task.task", fake_module)
        with pytest.raises(te.ContractError, match="Harbor could not validate"):
            te._harbor_task_checksum(task_dir)

    runtime_task = tmp_path / "runtime-task"
    runtime_task.mkdir()
    report = te._check_runtime(_ns(task_dir=runtime_task, mock_agent=None))
    assert report["valid"] is False
    assert any(check["name"] == "task_validation" and not check["passed"] for check in report["checks"])


def test_agent_identity_and_proof_control_errors(tmp_path: Path) -> None:
    with pytest.raises(te.ContractError, match="nonempty text or null"):
        te._agent_identity({"name": "", "import_path": None})
    with pytest.raises(te.ContractError, match="explicitly identify its agent"):
        te._agent_identity({"name": None, "import_path": None})

    task_dir = tmp_path / "proof-control-task"
    (task_dir / "private").mkdir(parents=True)
    control = task_dir / "private/control.py"
    control.write_text("class Agent: pass\n", encoding="utf-8")

    with pytest.raises(te.ContractError, match="task-specific mutation rationale"):
        te._proof_control(task_dir, "custom.mod:Agent", control, " ", arm="negative")
    with pytest.raises(te.ContractError, match="retained regular file"):
        te._proof_control(task_dir, "custom.mod:Agent", task_dir / "private/missing.py", "reason", arm="negative")

    empty_control = task_dir / "private/empty.py"
    empty_control.write_text("", encoding="utf-8")
    with pytest.raises(te.ContractError, match="nonempty and stay under private"):
        te._proof_control(task_dir, "custom.mod:Agent", empty_control, "reason", arm="negative")


def test_record_and_validate_run_inputs_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    symlink_task = _init_task(tmp_path, "run-input-symlink")
    target = tmp_path / "target-dir"
    target.mkdir()
    link = symlink_task / "private/job-link"
    link.symlink_to(target)
    with pytest.raises(te.ContractError, match="must not be a symlink"):
        te._record_run_inputs(
            _ns(
                task_dir=symlink_task,
                job_dir=link,
                arm="nop",
                negative_agent=None,
                negative_source=None,
                negative_rationale=None,
            )
        )

    outside_task = _init_task(tmp_path, "run-input-outside")
    with pytest.raises(te.ContractError, match="must stay under private"):
        te._record_run_inputs(
            _ns(
                task_dir=outside_task,
                job_dir=outside_task / "task/job",
                arm="nop",
                negative_agent=None,
                negative_source=None,
                negative_rationale=None,
            )
        )

    duplicate_task = _init_task(tmp_path, "run-input-duplicate")
    job_dir = (duplicate_task / "private/jobs/recorded").resolve()
    output = te._run_input_path(duplicate_task, job_dir)
    _write_json(output, {})
    with pytest.raises(te.ContractError, match="run inputs already recorded"):
        te._record_run_inputs(
            _ns(
                task_dir=duplicate_task,
                job_dir=job_dir,
                arm="nop",
                negative_agent=None,
                negative_source=None,
                negative_rationale=None,
            )
        )

    digest = "sha256:" + "0" * 64
    with monkeypatch.context() as patch:
        patch.setattr(te, "_validate_reproducibility", lambda task_dir: {"task_tree_sha256": digest})
        negative_task = _init_task(tmp_path, "run-input-negative")
        with pytest.raises(te.ContractError, match="require --control-agent"):
            te._record_run_inputs(
                _ns(
                    task_dir=negative_task,
                    job_dir=negative_task / "private/jobs/negative",
                    arm="negative",
                    negative_agent=None,
                    negative_source=None,
                    negative_rationale=None,
                )
            )

        nop_task = _init_task(tmp_path, "run-input-nop")
        with pytest.raises(te.ContractError, match="control options apply only"):
            te._record_run_inputs(
                _ns(
                    task_dir=nop_task,
                    job_dir=nop_task / "private/jobs/nop",
                    arm="nop",
                    negative_agent="custom.mod:Agent",
                    negative_source=Path("private/control.py"),
                    negative_rationale="Mutation rationale.",
                )
            )

    task_dir = tmp_path / "run-input-validation"
    task_dir.mkdir()
    job_dir = task_dir / "private/jobs/job-1"
    digest = "sha256:" + "0" * 64
    checksum = "a" * 64
    base_receipt = {
        "schema": te.RUN_INPUT_SCHEMA,
        "arm": "nop",
        "job_dir": "private/jobs/job-1",
        "task_tree_sha256": digest,
        "task_checksum": checksum,
        "negative_control": None,
    }
    result = {"task_checksum": checksum, "config": {"agent": {"name": "nop"}}}

    _write_json(te._run_input_path(task_dir, job_dir), {})
    with pytest.raises(te.ContractError, match="do not match the versioned contract"):
        te._validate_run_inputs(task_dir, job_dir, "nop", result, digest, checksum)

    wrong_arm = {**base_receipt, "arm": "oracle"}
    _write_json(te._run_input_path(task_dir, job_dir), wrong_arm)
    with pytest.raises(te.ContractError, match="different Harbor job or proof arm"):
        te._validate_run_inputs(task_dir, job_dir, "nop", result, digest, checksum)

    negative_receipt = {**base_receipt, "arm": "negative", "negative_control": None}
    negative_result = {"task_checksum": checksum, "config": {"agent": {"name": "custom.mod:Agent"}}}
    _write_json(te._run_input_path(task_dir, job_dir), negative_receipt)
    with pytest.raises(te.ContractError, match="require retained control source"):
        te._validate_run_inputs(task_dir, job_dir, "negative", negative_result, digest, checksum)

    invalid_control = {
        "agent": 1,
        "source_path": "private/control.py",
        "source_sha256": "sha256:" + "0" * 64,
        "rationale": "Mutation rationale.",
    }
    _write_json(
        te._run_input_path(task_dir, job_dir),
        {**negative_receipt, "negative_control": invalid_control},
    )
    with pytest.raises(te.ContractError, match="control agent and source_path must be strings"):
        te._validate_run_inputs(task_dir, job_dir, "negative", negative_result, digest, checksum)


def test_arm_from_result_and_validation_from_jobs_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_dir = tmp_path / "validation-jobs"
    task_dir.mkdir()
    with pytest.raises(te.ContractError, match="reward must be numeric or null"):
        te._arm_from_result(
            task_dir,
            task_dir / "job",
            task_dir / "result.json",
            {"verifier_result": {"rewards": {"reward": True}}, "config": {"job_id": "j"}},
        )
    with pytest.raises(te.ContractError, match="nonempty config.job_id"):
        te._arm_from_result(task_dir, task_dir / "job", task_dir / "result.json", {})

    with pytest.raises(te.ContractError, match="Harbor version must be nonempty"):
        te._validation_from_jobs(task_dir, [], [], [], "")

    digest = "sha256:" + "0" * 64
    checksum = "a" * 64

    def run_case(
        *,
        check_fail_oracle: bool = False,
        duplicate_job_dir: bool = False,
        checksums: list[str] | None = None,
        modes: list[str] | None = None,
        task_mode: str = "separate",
    ) -> dict[str, Any]:
        local_task = tmp_path / f"validation-case-{run_case.counter}"
        run_case.counter += 1
        local_task.mkdir()
        values = [str(index) for index in range(5)]
        checksums = checksums or [checksum] * 5
        modes = modes or ["separate"] * 5
        job_dirs = [local_task / "private/jobs" / f"job-{index}" for index in range(5)]
        job_ids = [f"job-id-{index}" for index in range(5)]

        def fake_job_result(
            _task_dir: Path, value: str | Path, *, arm: str
        ) -> tuple[Path, Path, dict[str, Any]]:
            index = int(str(value))
            return (
                job_dirs[index],
                job_dirs[index] / "result.json",
                {
                    "task_checksum": checksums[index],
                    "verifier_environment_mode": modes[index],
                    "config": {"agent": {"name": "nop" if index < 2 else "oracle" if index < 4 else "negative"}},
                },
            )

        def fake_checks(_job_dir: Path) -> list[dict[str, str]]:
            index = int(_job_dir.name.rsplit("-", 1)[1])
            oracle_fail = check_fail_oracle and index in (2, 3)
            passed = index in (2, 3) and not oracle_fail
            return [{"check_id": "fixture", "status": "PASS" if passed else "FAIL"}]

        def fake_arm(
            _task_dir: Path, job_dir: Path, result_path: Path, _result: dict[str, Any]
        ) -> dict[str, Any]:
            index = int(job_dir.name.rsplit("-", 1)[1])
            selected_dir = job_dirs[0] if duplicate_job_dir and index == 1 else job_dir
            return {
                "job_id": job_ids[index],
                "job_dir": selected_dir.relative_to(local_task).as_posix(),
                "result_path": result_path.relative_to(local_task).as_posix(),
                "result_sha256": "sha256:" + "0" * 64,
                "reward": 0 if index in (0, 1, 4) else 1,
                "exception_present": False,
            }

        with monkeypatch.context() as patch:
            patch.setattr(
                te,
                "_validate_task",
                lambda _task_dir: {"verifier_environment_mode": task_mode, "isolation_status": "isolated"},
            )
            patch.setattr(te, "_validate_reproducibility", lambda _task_dir: {"task_tree_sha256": digest})
            patch.setattr(te, "_harbor_task_checksum", lambda _task_dir: checksum)
            patch.setattr(te, "_job_result", fake_job_result)
            patch.setattr(
                te,
                "_validate_run_inputs",
                lambda _task_dir, _job_dir, _arm, _result, _digest, _checksum: {
                    "agent": "fake",
                    "run_inputs_path": "private/run-inputs/fake.json",
                    "run_inputs_sha256": "sha256:" + "0" * 64,
                },
            )
            patch.setattr(te, "_job_check_rows", fake_checks)
            patch.setattr(te, "_arm_from_result", fake_arm)
            return te._validation_from_jobs(
                local_task,
                values[:2],
                values[2:4],
                values[4:],
                "0.20.0",
            )

    run_case.counter = 0
    with pytest.raises(te.ContractError, match="oracle reward 1 conflicts"):
        run_case(check_fail_oracle=True)
    with pytest.raises(te.ContractError, match="job directories must be distinct"):
        run_case(duplicate_job_dir=True)
    with pytest.raises(te.ContractError, match="one matching task checksum"):
        run_case(checksums=[checksum, "b" * 64, checksum, checksum, checksum])
    with pytest.raises(te.ContractError, match="must report separate verifier mode"):
        run_case(modes=["separate", "separate", "separate", "shared", "separate"])
    with pytest.raises(te.ContractError, match="differs from task/task.toml"):
        run_case(task_mode="shared")


def test_validation_record_and_contract_errors(tmp_path: Path) -> None:
    existing = _init_task(tmp_path, "validation-exists")
    (existing / "validation.json").write_text("{}", encoding="utf-8")
    with pytest.raises(te.ContractError, match="refusing to replace existing validation.json"):
        te._record_validation(
            _ns(
                task_dir=existing,
                nop_job_dir=[],
                oracle_job_dir=[],
                negative_job_dir=[],
                harbor_version="0.20.0",
                allow_aggregate_only=False,
                copy_job_dir=[],
            )
        )

    task_dir = tmp_path / "validation-contract"
    task_dir.mkdir()
    required_run_keys = {
        "job_id",
        "job_dir",
        "result_path",
        "result_sha256",
        "reward",
        "exception_present",
        "agent",
        "run_inputs_path",
        "run_inputs_sha256",
    }

    def make_run(index: int) -> dict[str, Any]:
        return {
            "job_id": f"job-{index}",
            "job_dir": f"private/jobs/job-{index}",
            "result_path": f"private/jobs/job-{index}/result.json",
            "result_sha256": "sha256:" + "0" * 64,
            "reward": 0,
            "exception_present": False,
            "agent": "fake",
            "run_inputs_path": f"private/run-inputs/{index}.json",
            "run_inputs_sha256": "sha256:" + "0" * 64,
        }

    base = {
        "schema": te.VALIDATION_SCHEMA,
        "harbor_version": "0.20.0",
        "task_checksum": "a" * 64,
        "task_tree_sha256": "sha256:" + "0" * 64,
        "verifier_environment_mode": "separate",
        "distinct_jobs": True,
        "container_freshness": "unverified",
        "minimum_runs": dict(te._MIN_VALIDATION_RUNS),
        "check_evidence": "per_check",
        "passed": True,
        "runs": {
            "nop": [make_run(0), make_run(1)],
            "oracle": [make_run(2), make_run(3)],
            "negative": [make_run(4)],
            "copy": [],
        },
    }
    cases: list[tuple[dict[str, Any], str]] = []
    cases.append(({**base, "harbor_version": " "}, "harbor_version must be nonempty"))
    cases.append(({**base, "runs": []}, "validation.runs fields"))
    cases.append(({**base, "runs": {**base["runs"], "nop": []}}, "does not meet the minimum run count"))
    missing_key = copy.deepcopy(base)
    del missing_key["runs"]["nop"][0]["job_id"]
    cases.append((missing_key, "runs.nop fields do not match"))
    extra_key = copy.deepcopy(base)
    extra_key["runs"]["nop"][0]["extra"] = True
    cases.append((extra_key, "carries fields outside"))
    assert required_run_keys == set(make_run(0))

    for value, message in cases:
        _write_json(task_dir / "validation.json", value)
        with pytest.raises(te.ContractError, match=message):
            te._validate_validation(task_dir)


def test_finalize_precondition_errors(tmp_path: Path) -> None:
    empty = _init_task(tmp_path, "finalize-empty")
    with pytest.raises(te.ContractError, match="prepare canonical ATIF evidence"):
        te._finalize(
            _ns(
                task_dir=empty,
                status="no_candidate",
                human_reviewed=False,
                worked_well=[],
                did_not_work=[],
                reason=[],
            )
        )

    finalized = _finalized_task(tmp_path, "finalize-repeat", status="no_candidate")
    with pytest.raises(te.ContractError, match="already been finalized"):
        te._finalize(
            _ns(
                task_dir=finalized,
                status="no_candidate",
                human_reviewed=False,
                worked_well=[],
                did_not_work=[],
                reason=[],
            )
        )

    with_validation = _prepared_task(tmp_path, "finalize-with-validation", review=True)
    _write_json(with_validation / "candidate.json", _valid_candidate("no_candidate"))
    (with_validation / "validation.json").write_text("{}", encoding="utf-8")
    with pytest.raises(te.ContractError, match="no_candidate workspaces must not include validation.json"):
        te._finalize(
            _ns(
                task_dir=with_validation,
                status="no_candidate",
                human_reviewed=False,
                worked_well=[],
                did_not_work=[],
                reason=[],
            )
        )


def test_check_workspace_integrity_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    empty = _init_task(tmp_path, "check-empty")
    result = te._check(_ns(task_dir=empty))
    assert "source has not been prepared" in result["errors"]

    with monkeypatch.context() as patch:
        patch.setattr(te, "_repairs", lambda task_dir: [{}, {}, {}, {}])
        budget = _prepared_task(tmp_path, "check-repair-budget")
        result = te._check(_ns(task_dir=budget))
        assert any("repair ledger exceeds" in error for error in result["errors"])

        patch.setattr(te, "_repairs", lambda task_dir: [{}])
        post_repair = _prepared_task(tmp_path, "check-post-repair")
        (post_repair / "validation.json").write_text("{}", encoding="utf-8")
        result = te._check(_ns(task_dir=post_repair))
        assert any("fresh record-reproducibility first" in error for error in result["errors"])

    nonprivate = _prepared_task(tmp_path, "check-nonprivate")
    if os.name == "posix":
        (nonprivate / "safe/trace.atif.json").chmod(0o644)
        result = te._check(_ns(task_dir=nonprivate))
        assert any("safe_path is not owner-private" in error for error in result["errors"])

    report_mismatch = _prepared_task(tmp_path, "check-report-mismatch")
    report_path = report_mismatch / "safe/privacy.json"
    report = _read_json(report_path)
    report["extra"] = True
    _write_json(report_path, report)
    result = te._check(_ns(task_dir=report_mismatch))
    assert any("privacy report does not match the summary" in error for error in result["errors"])

    audit_mismatch = _prepared_task(tmp_path, "check-audit-mismatch")
    audit_path = audit_mismatch / "private/privacy-audit.json"
    audit = _read_json(audit_path)
    audit["schema"] = "wrong"
    _write_json(audit_path, audit)
    result = te._check(_ns(task_dir=audit_mismatch))
    assert any("privacy audit does not match the safe ATIF" in error for error in result["errors"])

    review_mismatch = _prepared_task(tmp_path, "check-review-mismatch")
    audit_path = review_mismatch / "private/privacy-audit.json"
    audit = _read_json(audit_path)
    audit["review"] = {"complete": True, "reviewer_kind": None, "note": None}
    _write_json(audit_path, audit)
    result = te._check(_ns(task_dir=review_mismatch))
    assert any("privacy audit review does not match the summary" in error for error in result["errors"])

    reviewer_mismatch = _prepared_task(tmp_path, "check-reviewer-mismatch", review=True)
    audit_path = reviewer_mismatch / "private/privacy-audit.json"
    audit = _read_json(audit_path)
    audit["review"]["reviewer_kind"] = "human"
    _write_json(audit_path, audit)
    result = te._check(_ns(task_dir=reviewer_mismatch))
    assert any("privacy audit reviewer kind does not match the summary" in error for error in result["errors"])

    corrupt_audit = _prepared_task(tmp_path, "check-corrupt-audit")
    (corrupt_audit / "private/privacy-audit.json").write_text("{bad", encoding="utf-8")
    result = te._check(_ns(task_dir=corrupt_audit))
    assert any("could not read privacy audit" in error for error in result["errors"])

    no_privacy = _prepared_task(tmp_path, "check-no-privacy")
    summary_path = no_privacy / "summary.json"
    summary = _read_json(summary_path)
    summary["privacy"] = None
    _write_json(summary_path, summary)
    result = te._check(_ns(task_dir=no_privacy))
    assert "privacy report has not been prepared" in result["errors"]


def test_check_finalized_candidate_and_nocandidate_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def mutate_summary(task_dir: Path, mutate: Any) -> None:
        path = task_dir / "summary.json"
        summary = _read_json(path)
        mutate(summary)
        _write_json(path, summary)

    candidate_mismatch = _finalized_task(tmp_path, "check-candidate-mismatch")
    mutate_summary(
        candidate_mismatch,
        lambda summary: summary["candidate"].__setitem__("instruction", "Changed instruction."),
    )
    result = te._check(_ns(task_dir=candidate_mismatch))
    assert any("candidate record does not match the summary" in error for error in result["errors"])

    incomplete_privacy = _finalized_task(tmp_path, "check-incomplete-privacy")
    mutate_summary(
        incomplete_privacy,
        lambda summary: summary["privacy"].__setitem__("contextual_review_complete", False),
    )
    result = te._check(_ns(task_dir=incomplete_privacy))
    assert any("finalized candidate lacks a completed contextual privacy review" in error for error in result["errors"])

    wrong_mode = _finalized_task(tmp_path, "check-wrong-mode")
    with monkeypatch.context() as patch:
        patch.setattr(
            te,
            "_validate_task",
            lambda task_dir: {"verifier_environment_mode": "shared", "isolation_status": "isolated"},
        )
        patch.setattr(te, "_validate_reproducibility", lambda task_dir: {})
        result = te._check(_ns(task_dir=wrong_mode))
    assert any("verifier mode does not match" in error for error in result["errors"])

    wrong_isolation = _finalized_task(tmp_path, "check-wrong-isolation")
    mutate_summary(
        wrong_isolation,
        lambda summary: summary["environment"].__setitem__("isolation_status", "not_run"),
    )
    result = te._check(_ns(task_dir=wrong_isolation))
    assert any("isolation status does not match" in error for error in result["errors"])

    wrong_technical = _finalized_task(tmp_path, "check-wrong-technical")
    (wrong_technical / "validation.json").write_text("{}", encoding="utf-8")
    mutate_summary(
        wrong_technical,
        lambda summary: summary["environment"].update(
            {"technical_status": "passed", "status": "failed", "validation": "validation.json"}
        ),
    )
    with monkeypatch.context() as patch:
        patch.setattr(te, "_validate_validation", lambda task_dir: {"passed": False})
        result = te._check(_ns(task_dir=wrong_technical))
    assert any("technical status does not match Harbor evidence" in error for error in result["errors"])

    missing_validation_ref = _finalized_task(tmp_path, "check-validation-ref")
    (missing_validation_ref / "validation.json").write_text("{}", encoding="utf-8")
    mutate_summary(
        missing_validation_ref,
        lambda summary: summary["environment"].update({"technical_status": "passed", "status": "ready"}),
    )
    with monkeypatch.context() as patch:
        patch.setattr(te, "_validate_validation", lambda task_dir: {"passed": True})
        result = te._check(_ns(task_dir=missing_validation_ref))
    assert any("summary omits retained Harbor validation" in error for error in result["errors"])

    technical_without_file = _finalized_task(tmp_path, "check-technical-without-file")
    mutate_summary(
        technical_without_file,
        lambda summary: summary["environment"].update({"technical_status": "passed"}),
    )
    result = te._check(_ns(task_dir=technical_without_file))
    assert any("claims technical proof without validation.json" in error for error in result["errors"])

    unrun_not_unproven = _finalized_task(tmp_path, "check-unrun-not-unproven")
    mutate_summary(
        unrun_not_unproven,
        lambda summary: summary["environment"].update({"technical_status": "not_run", "status": "ready"}),
    )
    result = te._check(_ns(task_dir=unrun_not_unproven))
    assert any("unrun candidate must remain unproven" in error for error in result["errors"])

    no_candidate = _finalized_task(tmp_path, "check-nocandidate", status="no_candidate")
    (no_candidate / "summary.md").unlink()
    mutate_summary(
        no_candidate,
        lambda summary: summary["environment"].__setitem__("status", "ready"),
    )
    result = te._check(_ns(task_dir=no_candidate))
    assert any("no_candidate environment status must remain" in error for error in result["errors"])
    assert any("summary.md is missing" in error for error in result["errors"])

    corrupt_candidate = _finalized_task(tmp_path, "check-corrupt-candidate", status="no_candidate")
    _write_json(corrupt_candidate / "candidate.json", {})
    result = te._check(_ns(task_dir=corrupt_candidate))
    assert any("candidate fields do not match" in error for error in result["errors"])


def test_batch_manifest_prepare_and_status_errors(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    valid_member = {"task_id": "task-one", "atif": "source.json", "source_kind": "atif"}
    manifest_cases = [
        ({"schema": "wrong", "members": []}, "batch manifest fields do not match"),
        ({"schema": te.BATCH_SCHEMA, "members": []}, "members must be a nonempty list"),
        ({"schema": te.BATCH_SCHEMA, "members": [{}]}, r"member 0 fields do not match"),
        (
            {
                "schema": te.BATCH_SCHEMA,
                "members": [{**valid_member, "task_id": "Bad_ID"}],
            },
            "invalid task_id",
        ),
        (
            {"schema": te.BATCH_SCHEMA, "members": [valid_member, valid_member]},
            "duplicate task_id",
        ),
        (
            {
                "schema": te.BATCH_SCHEMA,
                "members": [{**valid_member, "atif": " "}],
            },
            "atif must be nonempty text",
        ),
        (
            {
                "schema": te.BATCH_SCHEMA,
                "members": [{**valid_member, "source_kind": "unknown"}],
            },
            "source_kind is not recognized",
        ),
    ]
    for payload, message in manifest_cases:
        _write_json(manifest_path, payload)
        with pytest.raises(te.ContractError, match=message):
            te._load_batch_manifest(manifest_path)

    root = tmp_path / ".eval-author" / "trace-environments"
    existing_task = _prepared_task(tmp_path, "batch-existing", root=root)
    source = tmp_path / "batch-existing-source.atif.json"
    manifest = tmp_path / "batch-prepare.json"
    _write_json(
        manifest,
        {
            "schema": te.BATCH_SCHEMA,
            "members": [
                {
                    "task_id": existing_task.name,
                    "atif": str(source),
                    "source_kind": "atif",
                }
            ],
        },
    )
    source.write_text('{"changed": true}', encoding="utf-8")
    result = te._batch_prepare(_ns(manifest=manifest, root=root))
    assert result["valid"] is False
    assert result["counts"] == {"failed": 1}
    assert "source digest differs" in result["members"][0]["error"]

    candidate = _finalized_task(tmp_path, "batch-candidate", root=root)
    no_candidate = _finalized_task(tmp_path, "batch-nocandidate", status="no_candidate", root=root)
    repair_budget = _init_task(tmp_path, "batch-repair-budget", root=root)
    for index in (1, 2, 3):
        _write_repair_receipt(repair_budget, index)
    invalid_repair = _init_task(tmp_path, "batch-repair-invalid", root=root)
    invalid_repairs_dir = invalid_repair / "private/repairs"
    invalid_repairs_dir.mkdir(parents=True)
    (invalid_repairs_dir / "repair-bad.json").write_text("{}", encoding="utf-8")
    status_manifest = tmp_path / "batch-status.json"
    _write_json(
        status_manifest,
        {
            "schema": te.BATCH_SCHEMA,
            "members": [
                {"task_id": candidate.name, "atif": "candidate.json", "source_kind": "atif"},
                {"task_id": no_candidate.name, "atif": "candidate.json", "source_kind": "atif"},
                {"task_id": repair_budget.name, "atif": "candidate.json", "source_kind": "atif"},
                {"task_id": invalid_repair.name, "atif": "candidate.json", "source_kind": "atif"},
            ],
        },
    )
    status = te._batch_status(_ns(manifest=status_manifest, root=root))
    by_id = {member["task_id"]: member for member in status["members"]}
    assert by_id[candidate.name]["status"] == "candidate_unproven"
    assert by_id[no_candidate.name]["status"] == "no_candidate"
    assert by_id[repair_budget.name]["repairs"] == 3
    assert by_id[repair_budget.name]["repair_budget"] == "exhausted"
    assert "repairs" not in by_id[invalid_repair.name]


def test_publication_prepare_review_and_export_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    symlink_root = tmp_path / "reject-symlinks"
    symlink_root.mkdir()
    target = tmp_path / "symlink-target.txt"
    target.write_text("target", encoding="utf-8")
    (symlink_root / "link").symlink_to(target)
    with pytest.raises(te.ContractError, match="safe export refuses symlink"):
        te._reject_symlinks(symlink_root)

    pending = _init_task(tmp_path, "pending-publication")
    with pytest.raises(te.ContractError, match="finalize the task workspace before export"):
        te._write_publication(pending, tmp_path / "pending-output")

    private_target = tmp_path / "private-target"
    private_target.mkdir()
    symlink_prepare = tmp_path / "symlink-prepare"
    symlink_prepare.mkdir()
    (symlink_prepare / "private").symlink_to(private_target)
    with pytest.raises(te.ContractError, match="publication staging directories must not be symlinks"):
        te._prepare_publication(_ns(task_dir=symlink_prepare))

    preview_task = _init_task(tmp_path, "prepare-preview")

    def fake_write_publication(task_dir: Path, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "data.txt").write_text("original", encoding="utf-8")

    with monkeypatch.context() as patch:
        patch.setattr(te, "_write_publication", fake_write_publication)
        first = te._prepare_publication(_ns(task_dir=preview_task))
        retained = Path(first["preview_dir"])
        (retained / "data.txt").write_text("tampered", encoding="utf-8")
        with pytest.raises(te.ContractError, match="retained publication preview changed"):
            te._prepare_publication(_ns(task_dir=preview_task))

    review_task = _init_task(tmp_path, "review-task")
    with pytest.raises(te.ContractError, match="publication review note must be nonempty"):
        te._review_publication(
            _ns(
                task_dir=review_task,
                preview_dir=Path("private/publications/x"),
                sha256="sha256:bad",
                reviewer_kind="agent",
                note=" ",
            )
        )

    symlink_review = tmp_path / "symlink-review"
    symlink_review.mkdir()
    (symlink_review / "private").symlink_to(private_target)
    with pytest.raises(te.ContractError, match="publication staging directories must not be symlinks"):
        te._review_publication(
            _ns(
                task_dir=symlink_review,
                preview_dir=private_target / "x",
                sha256="sha256:bad",
                reviewer_kind="agent",
                note="Reviewed.",
            )
        )

    relative_preview = review_task / "private/publications/preview-one"
    relative_preview.mkdir(parents=True)
    (relative_preview / "data.txt").write_text("data", encoding="utf-8")
    with pytest.raises(te.ContractError, match="does not match the reviewed digest"):
        te._review_publication(
            _ns(
                task_dir=review_task,
                preview_dir=Path("private/publications/preview-one"),
                sha256="sha256:bad",
                reviewer_kind="agent",
                note="Reviewed.",
            )
        )

    preview_directory = review_task / "private/publications/preview-directory"
    preview_directory.mkdir()
    symlink_preview = review_task / "private/publications/link-preview"
    symlink_preview.symlink_to(preview_directory)
    with pytest.raises(te.ContractError, match="publication preview must not be a symlink"):
        te._review_publication(
            _ns(
                task_dir=review_task,
                preview_dir=symlink_preview,
                sha256="sha256:bad",
                reviewer_kind="agent",
                note="Reviewed.",
            )
        )

    outside_preview = tmp_path / "outside-preview"
    outside_preview.mkdir()
    with pytest.raises(te.ContractError, match="review requires a retained private publication preview"):
        te._review_publication(
            _ns(
                task_dir=review_task,
                preview_dir=outside_preview,
                sha256="sha256:bad",
                reviewer_kind="agent",
                note="Reviewed.",
            )
        )

    symlink_export = tmp_path / "symlink-export"
    symlink_export.mkdir()
    (symlink_export / "private").symlink_to(private_target)
    with pytest.raises(te.ContractError, match="publication staging directories must not be symlinks"):
        te._export(_ns(task_dir=symlink_export, output_dir=tmp_path / "export-out"))

    inside_export = tmp_path / "inside-export"
    inside_export.mkdir()
    with pytest.raises(te.ContractError, match="export directory must be outside"):
        te._export(_ns(task_dir=inside_export, output_dir=inside_export / "out"))

    existing_output_task = tmp_path / "existing-export-output"
    existing_output_task.mkdir()
    existing_output = tmp_path / "existing-output-dir"
    existing_output.mkdir()
    with pytest.raises(te.ContractError, match="refusing to replace existing export directory"):
        te._export(_ns(task_dir=existing_output_task, output_dir=existing_output))

    bad_review_task = tmp_path / "bad-review-export"
    (bad_review_task / "private").mkdir(parents=True)
    _write_json(bad_review_task / "private/publication-review.json", {})
    with pytest.raises(te.ContractError, match="publication review does not match"):
        te._export(_ns(task_dir=bad_review_task, output_dir=tmp_path / "fresh-export-output"))

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused branch tests for task scaffolding and evidence modules."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "skills/eval-author-task-create/scripts"


@pytest.fixture
def modules(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    pipeline = importlib.import_module("task_pipeline")
    evidence = importlib.import_module("task_evidence")
    gym = importlib.import_module("gym_evidence")
    return SimpleNamespace(pipeline=pipeline, evidence=evidence, gym=gym)


def _write_json(path: Path, value: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _gap(name: str = "read") -> dict[str, object]:
    return {
        "name": name,
        "kind": "tool",
        "reason": "not_covered_by_any_input_report",
        "description": f"Use {name}.",
        "generation": {
            "focus": f"Exercise {name}.",
            "needed_tools": [name],
            "evidence_required": [{"kind": "tool_call", "tool": name}],
        },
    }


def _report(path: Path, *, covered: list[str] | None = None, uncovered: list[str] | None = None) -> Path:
    return _write_json(path, {"covered": covered or [], "uncovered": uncovered or []})


def _scaffold_paths(tmp_path: Path, task_slug: str = "cover-read") -> tuple[Path, Path]:
    proposal = tmp_path / ".eval-author" / "proposals" / f"{task_slug}-instruction.md"
    proposal.parent.mkdir(parents=True, exist_ok=True)
    proposal.write_text("Read the fixture and return the answer.\n", encoding="utf-8")
    draft = tmp_path / ".eval-author" / "task-drafts" / task_slug
    return proposal, draft


def _valid_contract(provider: str = "harbor") -> dict[str, object]:
    cases = {}
    for kind in ("reference", "incorrect", "agent"):
        cases[kind] = {
            "kind": kind,
            "requirement": "Return the expected result.",
            "health": [{"pointer": "/health", "equals": True}],
            "checks": [{"pointer": "/score", "min": 1, "max": 1}],
        }
    return {
        "task_id": "cover-read",
        "provider": provider,
        "native_run_id": "/native_run_id" if provider == "gym" else "/id",
        "alternative_not_applicable": "The result has one canonical answer.",
        "side_effect_not_applicable": "The task is read only.",
        "cases": cases,
    }


def _prepare_task(task: Path) -> None:
    task.mkdir(parents=True, exist_ok=True)
    (task / "instruction.md").write_text("Do the task.\n", encoding="utf-8")


def _prepare_harbor_manifest(
    modules,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    name: str = "manifest.json",
) -> tuple[Path, Path, Path]:
    import harbor.models.task.task

    monkeypatch.setattr(harbor.models.task.task, "Task", lambda path: SimpleNamespace(checksum="synthetic"))
    task = tmp_path / "task"
    _prepare_task(task)
    contract = _write_json(tmp_path / f"{name}.contract.json", _valid_contract("harbor"))
    manifest = tmp_path / name
    modules.evidence.prepare(task, contract, manifest)
    return task, contract, manifest


def test_task_pipeline_select_and_path_guards(tmp_path: Path, modules):
    pipeline = modules.pipeline
    with pytest.raises(pipeline.PipelineError, match="cannot read JSON"):
        pipeline._read_json(tmp_path / "missing.json")
    invalid = tmp_path / "invalid.json"
    invalid.write_text("{", encoding="utf-8")
    with pytest.raises(pipeline.PipelineError, match="cannot read JSON"):
        pipeline._read_json(invalid)
    scalar = _write_json(tmp_path / "scalar.json", [])
    with pytest.raises(pipeline.PipelineError, match="expected a JSON object"):
        pipeline._read_json(scalar)

    with pytest.raises(pipeline.PipelineError, match="tool name is empty"):
        pipeline.task_slug_for_tool("  ")
    assert pipeline.task_slug_for_tool("123") == "cover-tool-123"
    assert pipeline.task_slug_for_tool("!!!") == "cover-tool"

    report = _write_json(
        tmp_path / "report.json",
        {"uncovered_items": ["not-an-object", _gap()]},
    )
    assert pipeline._select(report, None)["actionable_count"] == 1
    with pytest.raises(pipeline.PipelineError, match="not an actionable"):
        pipeline._select(report, "missing")

    with pytest.raises(pipeline.PipelineError, match="draft output must be under"):
        pipeline._require_draft_destination(tmp_path / "outside")
    proposal = tmp_path / ".eval-author" / "proposals" / "cover-read-instruction.md"
    proposal.parent.mkdir(parents=True)
    pipeline._require_proposal_destination(proposal)
    with pytest.raises(pipeline.PipelineError, match="instruction file must be under"):
        pipeline._require_proposal_destination(tmp_path / "outside.md")

    draft = tmp_path / ".eval-author" / "task-drafts" / "wrong"
    with pytest.raises(pipeline.PipelineError, match="draft directory must be named"):
        pipeline._require_task_slug_paths(
            task_slug="cover-read",
            output=draft,
            task_name="owner/cover-read",
            instruction_file=proposal,
        )
    with pytest.raises(pipeline.PipelineError, match="final component of --task-name"):
        pipeline._require_task_slug_paths(
            task_slug="cover-read",
            output=draft.with_name("cover-read"),
            task_name="owner/wrong",
            instruction_file=proposal,
        )
    with pytest.raises(pipeline.PipelineError, match="instruction file must be under"):
        pipeline._require_task_slug_paths(
            task_slug="cover-read",
            output=draft.with_name("cover-read"),
            task_name="owner/cover-read",
            instruction_file=tmp_path / "cover-read-instruction.md",
        )


def test_task_pipeline_scaffold_gym_and_harbor_branches(
    tmp_path: Path,
    modules,
    monkeypatch: pytest.MonkeyPatch,
):
    pipeline = modules.pipeline
    report = _write_json(tmp_path / "report.json", {"uncovered_items": [_gap()]})
    proposal, draft = _scaffold_paths(tmp_path)

    common = dict(
        report_path=report,
        target="read",
        output=draft,
        task_name="owner/cover-read",
        description="Read a fixture.",
        author="Fixture Author",
        instruction_file=proposal,
    )
    draft.mkdir(parents=True)
    with pytest.raises(pipeline.PipelineError, match="already exists"):
        pipeline._scaffold(**common, provider="gym", gym_python="/unused")
    draft.rmdir()

    proposal.unlink()
    with pytest.raises(pipeline.PipelineError, match="cannot read instruction"):
        pipeline._scaffold(**common, provider="gym", gym_python="/unused")
    proposal.write_text(" \n", encoding="utf-8")
    with pytest.raises(pipeline.PipelineError, match="instruction file is empty"):
        pipeline._scaffold(**common, provider="gym", gym_python="/unused")
    proposal.write_text("Read the fixture.\n", encoding="utf-8")
    with pytest.raises(pipeline.PipelineError, match="--gym-python"):
        pipeline._scaffold(**common, provider="gym", gym_python=None)

    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(command)
        if "gym_scaffold.py" in " ".join(command):
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps({"written": True, "draft": str(draft)}),
                stderr="",
            )
        draft.mkdir(parents=True)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(pipeline.subprocess, "run", fake_run)
    gym_payload = pipeline._scaffold(**common, provider="gym", gym_python=sys.executable)
    assert gym_payload["written"] is True
    assert "gym_scaffold.py" in " ".join(calls[-1])

    monkeypatch.setattr(pipeline.shutil, "which", lambda _name: None)
    with pytest.raises(pipeline.PipelineError, match="harbor executable is not available"):
        pipeline._scaffold(**common, provider="harbor")

    monkeypatch.setattr(pipeline.shutil, "which", lambda _name: "/fake/harbor")
    harbor_payload = pipeline._scaffold(**common, provider="harbor")
    assert harbor_payload["valid"] is True
    assert (draft / "instruction.md").read_text(encoding="utf-8") == "Read the fixture.\n"
    shutil.rmtree(draft)

    monkeypatch.setattr(
        pipeline.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=1, stdout="", stderr="failed"),
    )
    with pytest.raises(pipeline.PipelineError, match="harbor task init failed"):
        pipeline._scaffold(**common, provider="harbor")

    monkeypatch.setattr(
        pipeline.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    with pytest.raises(pipeline.PipelineError, match="did not create the expected draft"):
        pipeline._scaffold(**common, provider="harbor")

    monkeypatch.setattr(
        pipeline.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="{", stderr=""),
    )
    with pytest.raises(pipeline.PipelineError, match="unavailable or returned no report"):
        pipeline._scaffold(**common, provider="gym", gym_python=sys.executable)
    monkeypatch.setattr(
        pipeline.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=1, stdout='{"written":true}', stderr=""),
    )
    with pytest.raises(pipeline.PipelineError, match="Gym scaffolding failed"):
        pipeline._scaffold(**common, provider="gym", gym_python=sys.executable)


def test_task_pipeline_run_ids_and_verify_supporting_evidence(tmp_path: Path, modules, monkeypatch):
    pipeline = modules.pipeline
    with pytest.raises(pipeline.PipelineError, match="must include input_reports"):
        pipeline._run_ids_from_report({}, report_path=tmp_path / "a.json", task_id="cover-read")
    with pytest.raises(pipeline.PipelineError, match=r"input_reports\[0\] must be an object"):
        pipeline._run_ids_from_report(
            {"input_reports": ["bad"]},
            report_path=tmp_path / "a.json",
            task_id="cover-read",
        )
    with pytest.raises(pipeline.PipelineError, match="must include subject"):
        pipeline._run_ids_from_report(
            {"input_reports": [{}]},
            report_path=tmp_path / "a.json",
            task_id="cover-read",
        )
    with pytest.raises(pipeline.PipelineError, match="non-empty string"):
        pipeline._run_ids_from_report(
            {"input_reports": [{"subject": {"task_id": "cover-read", "run_id": " "}}]},
            report_path=tmp_path / "a.json",
            task_id="cover-read",
        )

    before = _write_json(tmp_path / "before.json", {"uncovered_items": [_gap()]})
    reports = []
    for run_id in ("run-1", "run-2"):
        reports.append(
            _write_json(
                tmp_path / f"{run_id}.json",
                {
                    "covered": ["read"],
                    "uncovered": [],
                    "input_reports": [
                        {
                            "subject": {
                                "task_id": "cover-read",
                                "run_id": run_id,
                                "trace": str(tmp_path / f"{run_id}.atif.json"),
                            },
                            "item_kind": "capability",
                            "covered": [],
                        }
                    ],
                },
            )
        )
    agents = {
        run_id: {"trace": str(tmp_path / f"{run_id}.atif.json")}
        for run_id in ("run-1", "run-2")
    }
    import task_evidence

    monkeypatch.setattr(task_evidence, "verify_receipts", lambda paths, task_id: agents)
    with pytest.raises(pipeline.PipelineError, match="lacks supporting input evidence"):
        pipeline._verify(before, reports, "read")

    # Exercise the successful scaffold branch of main() without invoking Harbor.
    monkeypatch.setattr(pipeline, "_scaffold", lambda **kwargs: {"valid": True, "written": True})
    assert pipeline.main(
        [
            "scaffold",
            "--report",
            str(before),
            "--target",
            "read",
            "--out",
            str(tmp_path / ".eval-author/task-drafts/cover-read"),
            "--task-name",
            "owner/cover-read",
            "--description",
            "desc",
            "--author",
            "author",
            "--instruction-file",
            str(tmp_path / ".eval-author/proposals/cover-read-instruction.md"),
        ]
    ) == 0


def test_task_evidence_strict_json_digest_and_pointer(tmp_path: Path, modules):
    evidence = modules.evidence
    with pytest.raises(evidence.EvidenceError, match="nonfinite JSON"):
        evidence.loads('{"value": NaN}')
    with pytest.raises(evidence.EvidenceError, match="duplicate JSON key"):
        evidence.loads('{"value": 1, "value": 2}')
    with pytest.raises(evidence.EvidenceError, match="cannot read evidence"):
        evidence.read(tmp_path / "missing.json")
    _write_json(tmp_path / "list.json", [])
    with pytest.raises(evidence.EvidenceError, match="expected JSON object"):
        evidence.read(tmp_path / "list.json")
    with pytest.raises(evidence.EvidenceError, match="regular evidence file"):
        evidence.digest(tmp_path)

    file_task = tmp_path / "file-task"
    file_task.write_text("content", encoding="utf-8")
    with pytest.raises(evidence.EvidenceError, match="task must be a directory"):
        evidence.task_digest(file_task)
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / ".git").mkdir()
    (empty / ".git" / "ignored").write_text("ignored", encoding="utf-8")
    with pytest.raises(evidence.EvidenceError, match="task is empty"):
        evidence.task_digest(empty)
    linked = tmp_path / "linked"
    linked.mkdir()
    target = linked / "target.txt"
    target.write_text("target", encoding="utf-8")
    (linked / "link.txt").symlink_to(target)
    with pytest.raises(evidence.EvidenceError, match="task symlinks"):
        evidence.task_digest(linked)

    with pytest.raises(evidence.EvidenceError, match="absolute JSON pointer"):
        evidence.pointer({}, "relative")


@pytest.mark.parametrize(
    "mutation,message",
    [
        ("not_object", "contract must be an object"),
        ("task_id", "requires task_id"),
        ("provider", "provider must be"),
        ("native_run_id", "requires native_run_id"),
        ("gym_pointer", "maintained adapter"),
        ("cases", "requires cases"),
        ("case_object", "case must be an object"),
        ("kind", "unknown case kind"),
        ("requirement", "explain its requirement"),
        ("health", "nonempty health"),
        ("shape", "check requires pointer and equals"),
        ("pointer", "absolute JSON pointer"),
        ("bounds", "finite and ordered"),
        ("coverage", "reference, incorrect, and agent"),
    ],
)
def test_task_evidence_contract_validation_cases(modules, mutation, message):
    evidence = modules.evidence
    contract = _valid_contract("harbor")
    if mutation == "not_object":
        contract = []
    elif mutation == "task_id":
        contract["task_id"] = " "
    elif mutation == "provider":
        contract["provider"] = "other"
    elif mutation == "native_run_id":
        contract["native_run_id"] = "relative"
    elif mutation == "gym_pointer":
        contract["provider"] = "gym"
        contract["native_run_id"] = "/other"
    elif mutation == "cases":
        contract["cases"] = {}
    elif mutation == "case_object":
        contract["cases"]["reference"] = "bad"
    elif mutation == "kind":
        contract["cases"]["reference"]["kind"] = "other"
    elif mutation == "requirement":
        contract["cases"]["reference"]["requirement"] = " "
    elif mutation == "health":
        contract["cases"]["reference"]["health"] = []
    elif mutation == "shape":
        contract["cases"]["reference"]["checks"] = [{}]
    elif mutation == "pointer":
        contract["cases"]["reference"]["checks"] = [{"pointer": "score", "equals": 1}]
    elif mutation == "bounds":
        contract["cases"]["reference"]["checks"] = [{"pointer": "/score", "min": 2, "max": 1}]
    else:
        contract["cases"].pop("agent")
    with pytest.raises(evidence.EvidenceError, match=message):
        evidence.validate_contract(contract)


def test_task_evidence_prepare_manifest_main_and_cli_error(
    tmp_path: Path,
    modules,
    monkeypatch: pytest.MonkeyPatch,
):
    evidence = modules.evidence
    task, contract, manifest = _prepare_harbor_manifest(modules, tmp_path, monkeypatch)

    bad_previous = _write_json(tmp_path / "bad-previous.json", {"schema": "wrong"})
    with pytest.raises(evidence.EvidenceError, match="same task's previous manifest"):
        evidence.prepare(task, contract, tmp_path / "repair-1.json", bad_previous, "reason")
    mismatch = _write_json(
        tmp_path / "mismatch.json",
        {
            "schema": evidence.SCHEMA,
            "task_dir": str(task.resolve()),
            "contract": {"task_id": "other"},
        },
    )
    with pytest.raises(evidence.EvidenceError, match="requires the same task ID"):
        evidence.prepare(task, contract, tmp_path / "repair-2.json", mismatch, "reason")
    with pytest.raises(evidence.EvidenceError, match="requires --previous"):
        evidence.prepare(task, contract, tmp_path / "repair-3.json", None, "reason")

    unsupported = _write_json(tmp_path / "unsupported.json", {"schema": "wrong"})
    with pytest.raises(evidence.EvidenceError, match="unsupported manifest schema"):
        evidence.manifest_at(unsupported)
    invalid_manifest = evidence.read(manifest)
    invalid_manifest["repairs"] = "bad"
    invalid_path = _write_json(tmp_path / "invalid-manifest.json", invalid_manifest)
    with pytest.raises(evidence.EvidenceError, match="invalid repair ledger"):
        evidence.manifest_at(invalid_path)

    output = tmp_path / "main-prepared.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "task_evidence.py",
            "prepare",
            "--task-dir",
            str(task),
            "--contract",
            str(contract),
            "--out",
            str(output),
        ],
    )
    assert evidence.main() == 0
    assert output.is_file()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "task_evidence.py",
            "prepare",
            "--task-dir",
            str(task),
            "--contract",
            str(tmp_path / "missing-contract.json"),
            "--out",
            str(tmp_path / "never.json"),
        ],
    )
    assert evidence.main() == 1


def test_task_evidence_run_guardrails(tmp_path: Path, modules, monkeypatch: pytest.MonkeyPatch):
    evidence = modules.evidence
    task, _, manifest = _prepare_harbor_manifest(modules, tmp_path, monkeypatch)
    output = tmp_path / "receipt.json"
    result = tmp_path / "result.json"
    command = [sys.executable, "-c", "pass"]

    with pytest.raises(evidence.EvidenceError, match="timeout must be positive"):
        evidence.run(manifest, "reference", "run", output, result, None, command, timeout=0)
    with pytest.raises(evidence.EvidenceError, match="known case"):
        evidence.run(manifest, "unknown", "run", output, result, None, command)
    with pytest.raises(evidence.EvidenceError, match="purpose must be"):
        evidence.run(manifest, "reference", "run", output, result, None, command, purpose="other")
    with pytest.raises(evidence.EvidenceError, match="requires a fresh ATIF trace"):
        evidence.run(manifest, "agent", "run", output, result, None, command)
    same = tmp_path / "same.json"
    with pytest.raises(evidence.EvidenceError, match="distinct paths"):
        evidence.run(manifest, "reference", "run", same, same, None, command)
    with pytest.raises(evidence.EvidenceError, match="--gym-source applies only"):
        evidence.run(
            manifest,
            "reference",
            "run",
            output,
            result,
            None,
            command,
            gym_source=tmp_path / "gym.json",
        )

    changed = evidence.run(
        manifest,
        "reference",
        "run",
        output,
        result,
        None,
        [
            sys.executable,
            "-c",
            f"from pathlib import Path; Path({str(manifest)!r}).write_text(Path({str(manifest)!r}).read_text() + '\\n')",
        ],
    )
    assert changed["status"] == "infrastructure_error"
    assert "manifest changed" in changed["error"]

    gym_task = tmp_path / "gym-task"
    gym_task.mkdir()
    for name in ("dataset", "config", "runtime", "reset"):
        (gym_task / name).write_text("{}\n", encoding="utf-8")
    gym_contract = _valid_contract("gym")
    gym_contract["gym"] = {
        "dataset": "dataset",
        "config": "config",
        "runtime": "runtime",
        "reset": "reset",
        "dataset_row": 1,
    }
    gym_contract_path = _write_json(tmp_path / "gym-contract.json", gym_contract)
    gym_manifest = tmp_path / "gym-manifest.json"
    evidence.prepare(gym_task, gym_contract_path, gym_manifest)
    gym_output = tmp_path / "gym-receipt.json"
    gym_result = tmp_path / "gym-result.json"
    gym_source = _write_json(
        tmp_path / "gym-source.json",
        {
            "mode": "fixture",
            "report": str(tmp_path / "existing-report.json"),
            "inputs": {name: str(gym_task / name) for name in ("dataset", "config", "runtime", "reset")},
        },
    )
    (tmp_path / "existing-report.json").write_text("{}", encoding="utf-8")
    with pytest.raises(evidence.EvidenceError, match="Gym recording requires"):
        evidence.run(gym_manifest, "reference", "run", gym_output, gym_result, None, command)
    with pytest.raises(evidence.EvidenceError, match="must be fresh and outside"):
        evidence.run(
            gym_manifest,
            "reference",
            "run",
            gym_output,
            gym_result,
            None,
            command,
            gym_source=gym_source,
        )


def _harbor_receipt(
    evidence,
    tmp_path: Path,
    manifest: Path,
    *,
    name: str,
    run_id: str,
    native_run_id: str,
    score: int = 1,
    case: str = "reference",
    result_path: Path | None = None,
    write_result: bool = True,
) -> tuple[Path, Path]:
    result = result_path or tmp_path / f"{name}-native.json"
    if write_result:
        _write_json(
            result,
            {
                "id": native_run_id,
                "task_checksum": "synthetic",
                "exception_info": None,
                "health": True,
                "score": score,
            },
        )
    receipt = _write_json(
        tmp_path / f"{name}-receipt.json",
        {
            "schema": evidence.SCHEMA,
            "status": "passed",
            "returncode": 0,
            "purpose": "closure",
            "manifest": str(manifest.resolve()),
            "manifest_sha256": evidence.digest(manifest),
            "case": case,
            "result": str(result.resolve()),
            "result_sha256": evidence.digest(result),
            "native_run_id": native_run_id,
            "run_id": run_id,
        },
    )
    return receipt, result


def test_task_evidence_verify_receipt_edge_branches(
    tmp_path: Path,
    modules,
    monkeypatch: pytest.MonkeyPatch,
):
    evidence = modules.evidence
    _, _, manifest = _prepare_harbor_manifest(modules, tmp_path, monkeypatch)
    _, _, second_manifest = _prepare_harbor_manifest(modules, tmp_path, monkeypatch, name="manifest-2.json")
    second_payload = evidence.read(second_manifest)
    second_payload["fixture_variant"] = "second"
    _write_json(second_manifest, second_payload)

    failing_receipt, _ = _harbor_receipt(
        evidence,
        tmp_path,
        manifest,
        name="failing",
        run_id="run-failing",
        native_run_id="native-failing",
        score=0,
    )
    with pytest.raises(evidence.EvidenceError, match="satisfy declared health and behavior"):
        evidence.verify_receipts([failing_receipt], "cover-read")

    blank_run, _ = _harbor_receipt(
        evidence,
        tmp_path,
        manifest,
        name="blank-run",
        run_id="",
        native_run_id="native-blank",
    )
    with pytest.raises(evidence.EvidenceError, match="run IDs must be nonempty"):
        evidence.verify_receipts([blank_run], "cover-read")

    first, result = _harbor_receipt(
        evidence,
        tmp_path,
        manifest,
        name="duplicate-result-1",
        run_id="run-duplicate-1",
        native_run_id="native-duplicate-1",
    )
    second, _ = _harbor_receipt(
        evidence,
        tmp_path,
        manifest,
        name="duplicate-result-2",
        run_id="run-duplicate-2",
        native_run_id="native-duplicate-2",
        result_path=result,
        write_result=False,
    )
    ids = iter(["native-duplicate-1", "native-duplicate-2"])
    monkeypatch.setattr(evidence, "native_identity", lambda native, manifest: next(ids))
    with pytest.raises(evidence.EvidenceError, match="native results must be distinct"):
        evidence.verify_receipts([first, second], "cover-read")
    monkeypatch.undo()

    one, _ = _harbor_receipt(
        evidence,
        tmp_path,
        manifest,
        name="mixed-1",
        run_id="mixed-1",
        native_run_id="native-mixed-1",
    )
    two, _ = _harbor_receipt(
        evidence,
        tmp_path,
        second_manifest,
        name="mixed-2",
        run_id="mixed-2",
        native_run_id="native-mixed-2",
    )
    with pytest.raises(evidence.EvidenceError, match="same manifest revision"):
        evidence.verify_receipts([one, two], "cover-read")

    gym_task = tmp_path / "gym-verify-task"
    gym_task.mkdir()
    for name in ("dataset", "config", "runtime", "reset"):
        (gym_task / name).write_text("{}\n", encoding="utf-8")
    gym_contract = _valid_contract("gym")
    gym_contract["gym"] = {
        "dataset": "dataset",
        "config": "config",
        "runtime": "runtime",
        "reset": "reset",
        "dataset_row": 1,
    }
    gym_contract_path = _write_json(tmp_path / "gym-verify-contract.json", gym_contract)
    gym_manifest = tmp_path / "gym-verify-manifest.json"
    evidence.prepare(gym_task, gym_contract_path, gym_manifest)
    gym_result = _write_json(
        tmp_path / "gym-native.json",
        {"native_run_id": "native-gym", "health": True, "score": 1},
    )
    gym_trace = _write_json(tmp_path / "gym-trace.json", {"schema_version": "ATIF-v1.7"})
    gym_receipt = _write_json(
        tmp_path / "gym-receipt.json",
        {
            "schema": evidence.SCHEMA,
            "status": "passed",
            "returncode": 0,
            "purpose": "closure",
            "manifest": str(gym_manifest.resolve()),
            "manifest_sha256": evidence.digest(gym_manifest),
            "case": "agent",
            "result": str(gym_result.resolve()),
            "result_sha256": evidence.digest(gym_result),
            "trace": str(gym_trace.resolve()),
            "gym_source": str(_write_json(tmp_path / "gym-src.json", {})),
            "native_run_id": "native-gym",
            "run_id": "run-gym",
        },
    )
    import gym_evidence

    monkeypatch.setattr(gym_evidence, "build", lambda *args, **kwargs: {"changed": True})
    with pytest.raises(evidence.EvidenceError, match="Gym native source artifacts changed"):
        evidence.verify_receipts([gym_receipt], "cover-read")


def test_task_evidence_identity_and_manifest_task_id_guards(
    tmp_path: Path,
    modules,
    monkeypatch: pytest.MonkeyPatch,
):
    evidence = modules.evidence
    with pytest.raises(evidence.EvidenceError, match="native run identity"):
        evidence.native_identity(
            {"id": 42},
            {"contract": {"provider": "gym", "native_run_id": "/id"}},
        )

    _, _, manifest = _prepare_harbor_manifest(modules, tmp_path, monkeypatch, name="wrong-task.json")
    payload = evidence.read(manifest)
    payload["contract"]["task_id"] = "other-task"
    _write_json(manifest, payload)
    receipt, _ = _harbor_receipt(
        evidence,
        tmp_path,
        manifest,
        name="wrong-task",
        run_id="run-wrong-task",
        native_run_id="native-wrong-task",
    )
    with pytest.raises(evidence.EvidenceError, match="manifest task_id differs"):
        evidence.verify_receipts([receipt], "cover-read")


def test_gym_evidence_jsonl_snapshot_and_source_paths(tmp_path: Path, modules):
    gym = modules.gym
    source = tmp_path / "rows.jsonl"
    source.write_text("\n", encoding="utf-8")
    with pytest.raises(modules.evidence.EvidenceError, match="blank JSONL"):
        gym.jsonl(source)
    source.write_text("{", encoding="utf-8")
    with pytest.raises(modules.evidence.EvidenceError, match="invalid native JSONL"):
        gym.jsonl(source)
    source.write_text("[]\n", encoding="utf-8")
    with pytest.raises(modules.evidence.EvidenceError, match="rows must be objects"):
        gym.jsonl(source)
    source.write_text("", encoding="utf-8")
    with pytest.raises(modules.evidence.EvidenceError, match="empty native JSONL"):
        gym.jsonl(source)

    task = tmp_path / "task"
    task.mkdir()
    for name in gym.INPUTS:
        (task / name).write_text("{}\n", encoding="utf-8")
    with pytest.raises(modules.evidence.EvidenceError, match="Gym contract requires"):
        gym.snapshot(task, {})
    with pytest.raises(modules.evidence.EvidenceError, match="requires dataset"):
        gym.snapshot(task, {"gym": {}})
    with pytest.raises(modules.evidence.EvidenceError, match="inside the prepared task"):
        gym.snapshot(
            task,
            {
                "gym": {
                    **{name: name for name in gym.INPUTS},
                    "dataset": "../outside",
                    "dataset_row": 1,
                }
            },
        )
    with pytest.raises(modules.evidence.EvidenceError, match="dataset_row"):
        gym.snapshot(task, {"gym": {**{name: name for name in gym.INPUTS}, "dataset_row": 2}})
    with pytest.raises(modules.evidence.EvidenceError, match="mode must be fixture or rollout"):
        gym.source_paths({"mode": "other"})


def _gym_context(tmp_path: Path, modules) -> tuple[Path, dict, dict]:
    task = tmp_path / "task"
    task.mkdir()
    for name in ("config", "runtime", "reset"):
        (task / name).write_text(f"{name}\n", encoding="utf-8")
    dataset_row = {
        "responses_create_params": {"input": [{"role": "user", "content": "Do it."}]},
        "amounts": [1, 2],
    }
    (task / "dataset").write_text(json.dumps(dataset_row) + "\n", encoding="utf-8")
    inputs = {name: str(task / name) for name in ("dataset", "config", "runtime", "reset")}
    manifest = {
        "task_dir": str(task.resolve()),
        "gym_inputs": {
            "files": {
                name: {"path": path, "sha256": modules.evidence.digest(Path(path))}
                for name, path in inputs.items()
            },
            "dataset_row": 1,
        },
        "contract": {"provider": "gym"},
    }
    return task, manifest, inputs


def _fixture_source(tmp_path: Path, inputs: dict[str, str]) -> dict:
    return {"mode": "fixture", "report": str(tmp_path / "report.json"), "inputs": inputs}


def test_gym_evidence_fixture_validation_branches(tmp_path: Path, modules):
    gym = modules.gym
    task, manifest, inputs = _gym_context(tmp_path, modules)
    source = _fixture_source(tmp_path, inputs)
    fixture = task / "fixtures.jsonl"
    fixture.write_text("{}\n", encoding="utf-8")
    report = _write_json(
        tmp_path / "report.json",
        {"fixture_path": str(fixture), "cases": [{"name": "correct", "kind": "full_reward", "observed_rewards": [1]}]},
    )
    case = {"kind": "agent"}
    with pytest.raises(modules.evidence.EvidenceError, match="cannot substitute"):
        gym.build(source, manifest, case, "closure", None)

    case = {"kind": "reference"}
    with pytest.raises(modules.evidence.EvidenceError, match="gym_case and gym_kind"):
        gym.build(source, manifest, case, "closure", None)

    _write_json(report, {"fixture_path": str(fixture), "cases": {}})
    case.update(gym_case="correct", gym_kind="full_reward")
    with pytest.raises(modules.evidence.EvidenceError, match="missing native verifier cases"):
        gym.build(source, manifest, case, "closure", None)

    _write_json(
        report,
        {"fixture_path": str(fixture), "cases": [{"name": "wrong", "kind": "full_reward", "observed_rewards": [1]}]},
    )
    with pytest.raises(modules.evidence.EvidenceError, match="identity mismatch"):
        gym.build(source, manifest, case, "closure", None)

    _write_json(
        report,
        {"fixture_path": str(fixture), "cases": [{"name": "correct", "kind": "full_reward", "observed_rewards": ["bad"]}]},
    )
    with pytest.raises(modules.evidence.EvidenceError, match="invalid native verifier observations"):
        gym.build(source, manifest, case, "closure", None)

    _write_json(
        report,
        {"fixture_path": str(fixture), "cases": [{"name": "correct", "kind": "full_reward", "observed_rewards": []}]},
    )
    with pytest.raises(modules.evidence.EvidenceError, match="missing observations"):
        gym.build(source, manifest, case, "closure", None)

    _write_json(
        report,
        {
            "fixture_path": str(tmp_path / "outside"),
            "cases": [{"name": "correct", "kind": "full_reward", "observed_rewards": [1]}],
        },
    )
    with pytest.raises(modules.evidence.EvidenceError, match="outside the prepared task"):
        gym.build(source, manifest, case, "closure", None)


def _rollout_context(tmp_path: Path, modules) -> tuple[dict, dict, Path]:
    task, manifest, inputs = _gym_context(tmp_path, modules)
    dataset = {
        "responses_create_params": {"input": [{"role": "user", "content": "Do it."}]},
        "amounts": [1, 2],
    }
    rollout = {
        **dataset,
        "reward": 1.0,
        "failure_reason": None,
        "_ng_task_index": 0,
        "_ng_rollout_index": 0,
        "_ng_rollout_id": "native-one",
        "ng_trajectory": {"rollout_id": "native-one"},
    }
    rollouts = tmp_path / "rollouts.jsonl"
    rollouts.write_text(json.dumps(rollout) + "\n", encoding="utf-8")
    verdict = {
        "rollout_id": "native-one",
        "_ng_task_index": 0,
        "_ng_rollout_index": 0,
        "verdict": "healthy",
    }
    verdicts = tmp_path / "verdicts.jsonl"
    verdicts.write_text(json.dumps(verdict) + "\n", encoding="utf-8")
    summary = _write_json(
        tmp_path / "summary.json",
        {
            "run": {
                "ignored_checks": [],
                "artifacts": {"records": 1},
                "verdicts": {"healthy": 1, "unhealthy": 0, "unobserved": 0},
            }
        },
    )
    source = {
        "mode": "rollout",
        "rollouts": str(rollouts),
        "row": 1,
        "verdicts": str(verdicts),
        "summary": str(summary),
        "inputs": inputs,
    }
    return manifest, source, rollouts


def test_gym_evidence_rollout_validation_branches(tmp_path: Path, modules):
    gym = modules.gym
    manifest, source, rollouts = _rollout_context(tmp_path, modules)
    case = {"kind": "agent"}

    source["row"] = 0
    with pytest.raises(modules.evidence.EvidenceError, match="one-based and present"):
        gym.build(source, manifest, case, "baseline", None)
    source["row"] = 1

    def mutate(mutator):
        value = json.loads(rollouts.read_text(encoding="utf-8").splitlines()[0])
        mutator(value)
        rollouts.write_text(json.dumps(value) + "\n", encoding="utf-8")

    mutate(lambda value: value.update(_ng_rollout_id="other"))
    with pytest.raises(modules.evidence.EvidenceError, match="inconsistent native Gym rollout identities"):
        gym.build(source, manifest, case, "baseline", None)
    mutate(lambda value: (value.update(_ng_rollout_id="native-one"), value.pop("failure_reason")))
    with pytest.raises(modules.evidence.EvidenceError, match="failed or lacks execution status"):
        gym.build(source, manifest, case, "baseline", None)
    mutate(lambda value: value.update(failure_reason=None, reward="bad"))
    with pytest.raises(modules.evidence.EvidenceError, match="missing or nonfinite Gym reward"):
        gym.build(source, manifest, case, "baseline", None)

    mutate(lambda value: value.update(reward=1.0, _ng_rollout_id="native-one"))
    verdict_path = Path(source["verdicts"])
    verdict = json.loads(verdict_path.read_text())
    verdict["_ng_task_index"] = 2
    verdict_path.write_text(json.dumps(verdict) + "\n", encoding="utf-8")
    with pytest.raises(modules.evidence.EvidenceError, match="different task or repeat"):
        gym.build(source, manifest, case, "baseline", None)
    verdict["_ng_task_index"] = 0
    verdict_path.write_text(json.dumps(verdict) + "\n", encoding="utf-8")

    trace = _write_json(tmp_path / "trace.json", {"schema_version": "ATIF-v1.7"})
    raw = rollouts.read_bytes()
    conversion = _write_json(
        tmp_path / "conversion.json",
        {
            "schema": "nemo.eval_author.gym_to_atif.v1",
            "basis": "unknown",
            "selected_line": 1,
            "gym_sha256": "sha256:" + hashlib.sha256(raw).hexdigest(),
            "atif_sha256": "sha256:" + modules.evidence.digest(trace),
        },
    )
    source["conversion"] = str(conversion)
    with pytest.raises(modules.evidence.EvidenceError, match="unknown Gym conversion basis"):
        gym.build(source, manifest, case, "closure", trace)

    with pytest.raises(modules.evidence.EvidenceError, match="closure requires a converted ATIF trace"):
        gym.build(source, manifest, case, "closure", None)

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
AUDIT_SCRIPTS = ROOT / "skills" / "eval-author-audit" / "scripts"
for path in (AUDIT_SCRIPTS, AUDIT_SCRIPTS / "audit_spec"):
    sys.path.insert(0, str(path))

import audit_spec._markdown as markdown
import audit_spec._schema as schema
import audit_spec.generate as generate
import audit_spec.measure as measure
import audit_spec.report as report
from audit_spec.measurements import _composite, trace_tools


def test_markdown_read_and_marker_errors(tmp_path: Path) -> None:
    with pytest.raises(markdown.AuditMarkdownError):
        markdown.extract_schema_block(tmp_path / "missing.md")

    path = tmp_path / "wrong-order.md"
    path.write_text(f"{markdown.END_MARKER}\n```yaml\na: 1\n```\n{markdown.BEGIN_MARKER}\n", encoding="utf-8")
    with pytest.raises(markdown.AuditMarkdownError, match="wrong order"):
        markdown.extract_schema_block(path)


def test_schema_non_mapping_and_source_read_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(schema, "_validate_json_schema", lambda _payload: None)
    with pytest.raises(schema.AuditSpecError, match="must be a mapping"):
        schema.validate_audit_spec([])

    with pytest.raises(schema.AuditSpecError, match="could not be read"):
        schema._validate_sources(
            {"sources": [{"path": "missing.txt", "sha256": "sha256:" + "a" * 64}]},
            audit_path=tmp_path / "audit.md",
        )


def test_schema_private_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    errors: list[str] = []
    assert schema._check_name("x", 1, errors) is None
    assert errors == ["x must be a string"]

    assert schema._matching_kind_context_errors(types.SimpleNamespace(instance=[])) == ()
    assert schema._matching_kind_context_errors(types.SimpleNamespace(instance={"kind": 1})) == ()

    bad_schema = tmp_path / "bad-schema.json"
    bad_schema.write_text('{"type": 123}', encoding="utf-8")
    monkeypatch.setattr(schema, "SCHEMA_PATH", bad_schema)
    with pytest.raises(schema.AuditEnvironmentError, match="bundled audit JSON Schema is invalid"):
        schema._validate_json_schema({})


def test_schema_yaml_import_and_parse_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "audit.md"
    path.write_text(
        f"{markdown.BEGIN_MARKER}\n```yaml\na: 1\n```\n{markdown.END_MARKER}\n",
        encoding="utf-8",
    )
    monkeypatch.setitem(sys.modules, "yaml", None)
    with pytest.raises(schema.AuditEnvironmentError, match="PyYAML is required"):
        schema.load_audit_spec(path)

    class BadYaml(types.ModuleType):
        class YAMLError(Exception):
            pass

        @staticmethod
        def safe_load(_value: str) -> object:
            raise BadYaml.YAMLError("bad yaml")

    monkeypatch.setitem(sys.modules, "yaml", BadYaml("yaml"))
    with pytest.raises(schema.AuditSpecError, match="audit YAML does not parse"):
        schema.load_audit_spec(path)


def test_generate_yaml_and_render_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "yaml", None)
    with pytest.raises(generate.AuditEnvironmentError, match="PyYAML is required to generate"):
        generate._load_yaml()

    class BadYaml(types.ModuleType):
        class YAMLError(Exception):
            pass

        @staticmethod
        def safe_load(_value: str) -> object:
            raise BadYaml.YAMLError("bad yaml")

    bad = BadYaml("yaml")
    items = tmp_path / "items.yaml"
    items.write_text("items: []\n", encoding="utf-8")
    with pytest.raises(generate.AuditSpecError, match="audit items YAML does not parse"):
        generate._load_items_file(items, bad)

    class NonListYaml(BadYaml):
        @staticmethod
        def safe_load(_value: str) -> object:
            return {"items": "not-a-list"}

    with pytest.raises(generate.AuditSpecError, match="must be a list"):
        generate._load_items_file(items, NonListYaml("yaml"))

    audit = tmp_path / "audit.md"
    audit.write_text(
        f"{markdown.BEGIN_MARKER}\n```yaml\na: 1\n```\n{markdown.END_MARKER}\n",
        encoding="utf-8",
    )
    with pytest.raises(generate.AuditSpecError, match="existing audit YAML does not parse"):
        generate._load_existing_audit(audit, bad)

    ethos = tmp_path / "ETHOS.md"
    ethos.write_text("---\nname: [bad\n---\n", encoding="utf-8")
    with pytest.raises(generate.AuditSpecError, match="ETHOS.md frontmatter YAML does not parse"):
        generate._agent_name(ethos.read_text(encoding="utf-8"), ethos, bad)

    wrong = tmp_path / "wrong.md"
    wrong.write_text("no audit markers\n", encoding="utf-8")
    with pytest.raises(generate.AuditMarkdownError, match="exactly one marked audit block"):
        generate._render_reconciled(wrong, {}, None)


def test_generate_main_environment_branch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(generate, "_load_yaml", lambda: (_ for _ in ()).throw(generate.AuditEnvironmentError("missing yaml")))
    code = generate.main(["--ethos", str(tmp_path / "ETHOS.md"), "--items", str(tmp_path / "items.yaml"), "--out", str(tmp_path / ".eval-author" / "audit.md")])
    assert code == 2
    assert "missing yaml" in capsys.readouterr().err


def test_generate_reconcile_adds_new_source() -> None:
    existing = [{"name": "old", "path": "old.txt"}]
    candidate = [{"name": "new", "path": "new.txt"}]
    assert generate._reconcile_sources(candidate, existing) == [
        {"name": "old", "path": "old.txt"},
        {"name": "new", "path": "new.txt"},
    ]


def test_measure_subject_and_harbor_errors(tmp_path: Path) -> None:
    with pytest.raises(measure.AuditTraceError, match="provide --trace or --trial-dir"):
        measure._subject(types.SimpleNamespace(trial_dir=None, trace=None, task_id=None, run_id=None))

    with pytest.raises(measure.AuditTraceError, match="trial directory does not exist"):
        measure._subject_from_trial_dir(tmp_path / "missing", task_id=None, run_id=None)

    trial = tmp_path / "trial"
    trial.mkdir()
    with pytest.raises(measure.AuditTraceError, match="did not emit an ATIF trace"):
        measure._subject_from_trial_dir(trial, task_id=None, run_id=None)

    with pytest.raises(measure.AuditTraceError, match="could not read Harbor result metadata"):
        result = trial / "result.json"
        result.write_text("not json", encoding="utf-8")
        measure._load_harbor_result(result)

    with pytest.raises(measure.AuditTraceError, match="must be a JSON object"):
        result.write_text("[]", encoding="utf-8")
        measure._load_harbor_result(result)

    with pytest.raises(measure.AuditTraceError, match="could not read Harbor ATIF trajectory"):
        measure._load_harbor_trajectory(tmp_path / "missing.json")


def test_measure_judgment_and_schema_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(measure.AuditMeasurementError, match="could not read"):
        measure._load_judgments(tmp_path / "missing.json", schema_path=tmp_path / "schema.json", label="judgments")

    bad = tmp_path / "bad.json"
    bad.write_text("[]", encoding="utf-8")
    with pytest.raises(measure.AuditMeasurementError, match="must be a JSON object"):
        measure._load_judgments(bad, schema_path=tmp_path / "schema.json", label="judgments")

    with pytest.raises(measure.AuditMeasurementError, match="no details JSON Schema"):
        measure._details_schema_path({"schema": "unknown"})

    monkeypatch.setitem(sys.modules, "jsonschema", None)
    with pytest.raises(measure.AuditEnvironmentError, match="jsonschema is required"):
        measure._validate_report({}, schema_path=tmp_path / "schema.json", label="x")

    assert measure._json({"b": 2, "a": 1}, compact=True) == '{"a":1,"b":2}'


def test_measure_main_audit_spec_branch(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(measure, "_measurement_methods", lambda _names: (_ for _ in ()).throw(measure.AuditSpecError("bad audit")))
    code = measure.main(["--audit", "audit.md", "--trace", "trace.json", "--out-dir", "out"])
    assert code == 1
    assert "bad audit" in capsys.readouterr().out


def test_measure_harbor_trial_and_schema_errors(tmp_path: Path) -> None:
    trace = tmp_path / "trial" / "agent" / "trajectory.json"
    assert measure._harbor_trial_dir_for_trace(trace) == tmp_path / "trial"
    assert measure._harbor_trial_dir_for_trace(tmp_path / "trace.json") is None
    assert measure._load_harbor_result(tmp_path / "missing.json") == {}

    with pytest.raises(measure.AuditEnvironmentError, match="could not load"):
        measure._validate_report({}, schema_path=tmp_path / "missing.json", label="x")
    bad_schema = tmp_path / "bad.json"
    bad_schema.write_text('{"type": 123}', encoding="utf-8")
    with pytest.raises(measure.AuditEnvironmentError, match="bundled x JSON Schema is invalid"):
        measure._validate_report({}, schema_path=bad_schema, label="x")


def test_report_path_and_input_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(report.AuditCoverageInputError, match="coverage file does not exist"):
        report._coverage_paths(files=[tmp_path / "missing.json"], dirs=None)
    with pytest.raises(report.AuditCoverageInputError, match="coverage directory does not exist"):
        report._coverage_paths(files=None, dirs=[tmp_path / "missing"])
    with pytest.raises(report.AuditCoverageInputError, match="no coverage.json files found"):
        report._coverage_paths(files=None, dirs=[tmp_path])

    with pytest.raises(report.AuditCoverageInputError, match="could not read coverage file"):
        report._load_coverage(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("[]", encoding="utf-8")
    with pytest.raises(report.AuditCoverageInputError, match="must be a JSON object"):
        report._load_coverage(bad)

    monkeypatch.setitem(sys.modules, "jsonschema", None)
    with pytest.raises(report.AuditEnvironmentError, match="jsonschema is required"):
        report._validate_json({}, schema_path=tmp_path / "schema.json", label="x", error_type=report.AuditCoverageInputError)

    assert report._json({"b": 2, "a": 1}, compact=True) == '{"a":1,"b":2}'


def test_report_needed_tools_from_capabilities() -> None:
    item = {"kind": "failure_case", "name": "f", "applies_to": ["cap"], "prohibited_tools": []}
    audit = {"cap": {"kind": "capability", "name": "cap", "required_tools": ["tool-a"]}}
    assert report._needed_tools(item, audit) == ["tool-a"]


def test_report_validation_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(report.AuditEnvironmentError, match="could not load"):
        report._validate_json({}, schema_path=tmp_path / "missing.json", label="x", error_type=report.AuditCoverageInputError)
    bad_schema = tmp_path / "bad.json"
    bad_schema.write_text('{"type": 123}', encoding="utf-8")
    with pytest.raises(report.AuditEnvironmentError, match="bundled x JSON Schema is invalid"):
        report._validate_json({}, schema_path=bad_schema, label="x", error_type=report.AuditCoverageInputError)
    good_schema = tmp_path / "good.json"
    good_schema.write_text('{"type":"object","required":["x"]}', encoding="utf-8")
    with pytest.raises(report.AuditCoverageInputError, match="failed its JSON Schema"):
        report._validate_json({}, schema_path=good_schema, label="x", error_type=report.AuditCoverageInputError)

    audit = {"schema": "s", "agent": "a", "status": "draft", "items": [{"name": "cap", "kind": "capability"}]}
    coverage = {
        "audit": {"schema": "s", "agent": "a", "item_count": 1, "status": "draft"},
        "item_kind": "capability",
        "item_kind_count": 2,
        "covered": [],
    }
    with pytest.raises(report.AuditCoverageInputError, match="item_kind_count"):
        report._validate_coverage_matches_audit(coverage=coverage, coverage_path=tmp_path / "c.json", audit=audit, audit_counts={"capability": 1}, audit_item_kinds={"cap": "capability"})
    coverage["item_kind_count"] = 1
    coverage["covered"] = ["cap"]
    audit_item_kinds = {"cap": "tool"}
    with pytest.raises(report.AuditCoverageInputError, match="has kind"):
        report._validate_coverage_matches_audit(coverage=coverage, coverage_path=tmp_path / "c.json", audit=audit, audit_counts={"capability": 1}, audit_item_kinds=audit_item_kinds)


def test_report_main_audit_and_report_branches(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(report, "load_audit_spec", lambda _path: (_ for _ in ()).throw(report.AuditSpecError("bad audit")))
    assert report.main(["--audit", "a", "--coverage", "c", "--out", "o"]) == 1
    assert "bad audit" in capsys.readouterr().out

    monkeypatch.setattr(report, "load_audit_spec", lambda _path: {"items": []})
    monkeypatch.setattr(report, "_coverage_paths", lambda **_kwargs: [Path("c.json")])
    monkeypatch.setattr(report, "_load_coverage", lambda _path: report.CoverageInput(path=Path("c.json"), payload={}))
    monkeypatch.setattr(report, "_aggregate", lambda **_kwargs: {})
    monkeypatch.setattr(report, "_validate_report", lambda _report: (_ for _ in ()).throw(report.AuditCoverageReportError("bad report")))
    assert report.main(["--audit", "a", "--coverage", "c", "--out", "o"]) == 1
    assert "bad report" in capsys.readouterr().out


def test_composite_unsupported_and_missing_reasons() -> None:
    result = _composite._evidence_result(
        "item",
        0,
        {"kind": "not-a-kind", "description": "x"},
        calls_by_tool={},
        judgments_by_target={},
    )
    assert result["measurement"] == "unsupported"
    assert result["status"] == "unsupported"

    spec = _composite.CompositeSpec(
        method_name="m",
        item_kind="capability",
        details_schema="d",
        judgments_schema="j",
        tool_gate=_composite.ToolGateSpec("required_tools", "tool_results", True, "missing_tool"),
    )
    reasons = _composite._missing_reasons(
        tool_results=[{"status": "satisfied"}],
        evidence_results=[
            {"measurement": "judged", "status": "missing"},
            {"measurement": "x", "status": "unsupported"},
        ],
        spec=spec,
    )
    assert "judged_evidence_not_satisfied" in reasons
    assert "unsupported_evidence_kind" in reasons


def test_composite_judgment_validation_errors() -> None:
    spec = _composite.CompositeSpec(
        method_name="m",
        item_kind="capability",
        details_schema="d",
        judgments_schema="j",
        tool_gate=_composite.ToolGateSpec("required_tools", "tool_results", True, "missing_tool"),
    )
    audit_items = [
        {
            "name": "cap",
            "kind": "capability",
            "evidence_required": [
                {"kind": "tool_call", "tool": "t", "description": "d"},
                {"kind": "outcome", "description": "o"},
            ],
        }
    ]
    judgments = {
        "judgments": [
            {"capability": "unknown", "evidence_index": 0, "kind": "outcome", "description": "o"},
            {"capability": "cap", "evidence_index": 99, "kind": "outcome", "description": "o"},
            {"capability": "cap", "evidence_index": 0, "kind": "outcome", "description": "d"},
            {"capability": "cap", "evidence_index": 1, "kind": "tool_call", "description": "o"},
            {"capability": "cap", "evidence_index": 1, "kind": "outcome", "description": "wrong"},
            {"capability": "cap", "evidence_index": 1, "kind": "outcome", "description": "o"},
            {"capability": "cap", "evidence_index": 1, "kind": "outcome", "description": "o"},
        ]
    }
    with pytest.raises(ValueError) as exc_info:
        _composite._judgments_by_target(audit_items, judgments, spec=spec)
    message = str(exc_info.value)
    assert "unknown capability" in message
    assert "missing evidence index" in message
    assert "targets deterministic evidence kind" in message
    assert "does not match audit evidence kind" in message
    assert "description does not match" in message
    assert "duplicates capability" in message


def test_trace_tools_skips_blank_tool_names() -> None:
    trajectory = types.SimpleNamespace(
        trajectory_id=None,
        steps=[
            types.SimpleNamespace(
                step_id=1,
                tool_calls=[types.SimpleNamespace(function_name=""), types.SimpleNamespace(function_name="  ")],
            )
        ],
        subagent_trajectories=[],
    )
    assert trace_tools.collect_tool_calls(trajectory) == []


def test_report_main_environment_branch(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(report, "load_audit_spec", lambda _path: (_ for _ in ()).throw(report.AuditEnvironmentError("missing schema")))
    code = report.main(["--audit", "audit.md", "--coverage", "coverage.json", "--out", "report.json"])
    assert code == 2
    assert "missing schema" in capsys.readouterr().out

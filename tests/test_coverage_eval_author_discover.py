# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused branch tests for Eval Author's discovery helpers and providers."""

from __future__ import annotations

import asyncio
import io
import importlib
import importlib.util
import json
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
DISCOVER_SCRIPTS = ROOT / "skills/eval-author-discover/scripts"


@pytest.fixture
def modules(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(DISCOVER_SCRIPTS))
    return SimpleNamespace(
        checks=importlib.import_module("_checks"),
        other_evals=importlib.import_module("_other_evals"),
        render_report=importlib.import_module("render_report"),
        discover=importlib.import_module("discover"),
        gym_explore=importlib.import_module("providers.gym._explore"),
        gym_judge=importlib.import_module("providers.gym._judge"),
        gym_probe=importlib.import_module("providers.gym._probe"),
        gym_solve=importlib.import_module("providers.gym._solve"),
        harbor_explore=importlib.import_module("providers.harbor._explore"),
        harbor_probe=importlib.import_module("providers.harbor._probe"),
        harbor_solve=importlib.import_module("providers.harbor._solve"),
    )


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _write_json(path: Path, value: object) -> Path:
    return _write(path, json.dumps(value))


def test_checks_format_report_and_advisories(modules):
    check = modules.checks.check
    results = [
        check("good", "runtime", modules.checks.PASS, "ready", hint="not printed"),
        check("warn", "runtime", modules.checks.WARN, "observed", hint="fix it", proven=False),
        check("bad", "validation", modules.checks.FAIL, "broken", hint="repair it"),
    ]
    formatted = modules.checks.format_report(results)
    assert formatted.splitlines() == [
        "Runtime",
        "  ✓ ready",
        "  ⚠ observed  (observed, not proven)",
        "      hint: fix it",
        "Validation",
        "  ✗ broken",
        "      hint: repair it",
    ]
    assert [item.name for item in modules.checks.advisories(results)] == ["warn"]


def test_other_evals_error_and_boundary_paths(tmp_path: Path, modules, monkeypatch):
    other = modules.other_evals

    def fail_run(*args, **kwargs):
        raise subprocess.TimeoutExpired("git", 1)

    monkeypatch.setattr(other.subprocess, "run", fail_run)
    assert other._git_files(tmp_path) is None

    real_iterdir = Path.iterdir

    def fail_iterdir(path: Path):
        if path == tmp_path:
            raise OSError("unreadable")
        return real_iterdir(path)

    monkeypatch.setattr(Path, "iterdir", fail_iterdir)
    assert other._entries(tmp_path) == []
    monkeypatch.undo()

    assert other._is_owned(tmp_path / "outside", set(), tmp_path / "repo") is False
    assert other._signals(tmp_path / "README.md") == set()
    assert other._signals(tmp_path / "eval.py") == {"eval-named file"}


def test_render_report_predicate_and_phase_branches(modules):
    renderer = modules.render_report
    assert renderer._judge_cell({"judge": {"status": "passed"}}) == "Valid"
    assert renderer._judge_cell({"judge": {"status": "failed"}}) == "Invalid"
    assert renderer._judge_cell({"judge": {"status": "blocked", "reason": "missing"}}) == "Blocked: missing"
    assert renderer._judge_cell({}) == "Not run"

    assert renderer._solve_cell({"solve": {"status": "passed", "results": [{"task": "t"}]}}) == "Ran 1 sampled"
    assert renderer._solve_cell({"solve": {"status": "passed", "results": [{}]}}) == "Verifier ran"
    assert renderer._solve_cell({"solve": {"status": "failed"}}) == "Failed"
    assert renderer._solve_cell({"solve": {"status": "not sampled"}}) == "Not sampled"
    assert renderer._partial_scan_note({"other_eval_scan": {"complete": True}}) == ""

    probe_invalid = renderer.render_summary(
        {
            "phases": {"probe": "invalid"},
            "runtime": {"harbor_importable": False, "harbor_cli": None},
        }
    )
    assert "Neither [Harbor]" in probe_invalid
    assert "uv tool install harbor" in probe_invalid

    manifests = [
        {"path": "one", "judge": {"status": "passed"}, "solve": {"status": "passed"}},
        {"path": "two", "judge": {"status": "failed"}, "solve": {"status": "failed"}},
        {"path": "three"},
    ]
    gym_summary = renderer._gym_readiness({"gym_manifests": manifests}, manifests)
    assert "validated 1 of the 2" in gym_summary
    assert "`two`" in gym_summary
    assert "I ran 2 of them end to end" in gym_summary
    assert "1 were not checked" in gym_summary

    assert renderer._phase_detail("explore", "invalid", {}) == "found no evals"
    solve_detail = renderer._phase_detail(
        "solve",
        "valid",
        {
            "datasets": [{"solve": {"results": [{"error": None}, {"error": "boom"}]}}],
            "gym_manifests": [],
        },
    )
    assert solve_detail == "1 of 2 sampled evals ran"

    operational = {
        "phases": {"probe": "valid", "explore": "valid", "judge": "valid", "solve": "valid"},
        "runnable": True,
        "configs": [],
        "datasets": [],
        "checks": [],
    }
    assert renderer._CELEBRATION in renderer.render_report(operational)


def test_gym_explore_and_probe_boundaries(tmp_path: Path, modules, monkeypatch):
    explore = modules.gym_explore
    candidate = explore.ConfigCandidate(path=tmp_path / "missing.yaml", data={}, parsed=False)
    assert explore.is_manifest(candidate) is False
    assert explore.jsonl_rows(tmp_path / "missing.jsonl") == 0
    assert (
        explore.is_cataloged(
            explore.GymManifest(
                path=tmp_path / "manifest.yaml",
                name=None,
                kind="environment",
                domain=None,
                dataset_count=0,
            )
        )
        is False
    )
    _write(tmp_path / "tasks.jsonl", "{}\n")
    _write(tmp_path / "instruction.template.md", "Do it\n")
    assert explore.extension_kind(tmp_path) == explore.PARAMETERIZED

    probe = modules.gym_probe
    monkeypatch.setattr(
        probe.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("missing cli")),
    )
    assert probe._version("/missing/gym") is None
    checks = probe.probe_checks(
        {"gym_available": False, "gym_version": None, "gym_cli": None},
        report_missing=True,
    )
    assert [item.name for item in checks] == ["gym"]
    assert checks[0].status == probe.WARN


def test_gym_judge_run_reports_and_conversion(tmp_path: Path, modules, monkeypatch):
    judge = modules.gym_judge

    monkeypatch.setattr(
        judge.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(subprocess.TimeoutExpired("gym", 1)),
    )
    timed_out = judge.run_gym("gym", ["env", "validate"], tmp_path)
    assert timed_out.error and "did not finish" in timed_out.error
    monkeypatch.setattr(
        judge.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("cannot spawn")),
    )
    spawn_error = judge.run_gym("gym", ["env", "validate"], tmp_path)
    assert spawn_error.error and "Cannot start NeMo Gym" in spawn_error.error

    long_error = "Error " + "x" * 400
    monkeypatch.setattr(
        judge.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=2, stdout="", stderr=long_error),
    )
    failed = judge.run_gym("gym", ["env", "validate"], tmp_path)
    assert failed.error.endswith("...")
    assert len(failed.error.split(": ", 1)[1]) == judge._BRIEF_CHARS

    for stdout in ("{\n", "[1]\n"):
        monkeypatch.setattr(
            judge.subprocess,
            "run",
            lambda *args, stdout=stdout, **kwargs: SimpleNamespace(returncode=0, stdout=stdout, stderr=""),
        )
        missing_report = judge.run_gym("gym", ["env", "validate"], tmp_path)
        assert "printed no JSON report" in missing_report.error

    both = tmp_path / "both"
    _write(both / "tests" / "test.sh", "#!/bin/sh\n")
    _write(both / "tests" / "verifier.py", "def verify(*args): return 1\n")
    with pytest.raises(judge.ConversionError, match="keep exactly one"):
        judge.convert(both, judge.PARAMETERIZED, tmp_path / "scratch")

    with pytest.raises(judge.ConversionError, match="Cannot read"):
        judge._read(tmp_path / "missing.txt")
    assert judge._workdir(tmp_path / "missing") == ""
    with pytest.raises(judge.ConversionError, match="is not JSON"):
        judge._row("{", 2)
    with pytest.raises(judge.ConversionError, match="needs a nonempty"):
        judge._row('{"task_id":"","task_data":{}}', 3)
    with pytest.raises(judge.ConversionError, match="has no task_data"):
        judge._render("Missing {{ task_data.value }}", {}, 4)

    parameterized = tmp_path / "parameterized"
    _write(parameterized / "instruction.template.md", "Value: {{ task_data.value }}\n")
    _write(parameterized / "tasks.jsonl", "\n" + json.dumps({"task_id": "first/task", "task_data": {"value": 1}}) + "\n")
    _write(parameterized / "tests" / "verifier.py", "def verify(*args): return 1\n")
    converted = judge.convert(parameterized, judge.PARAMETERIZED, tmp_path / "scratch")
    assert [item.name for item in converted] == ["first-task"]
    assert (converted[0].path / "instruction.md").read_text(encoding="utf-8") == "Value: 1\n"
    assert (converted[0].path / "tests" / "task_data.json").read_text(encoding="utf-8") == '{"value": 1}'

    duplicate = tmp_path / "duplicate"
    _write(duplicate / "instruction.template.md", "{{ task_data.value }}\n")
    _write(
        duplicate / "tasks.jsonl",
        json.dumps({"task_id": "a/b", "task_data": {"value": 1}})
        + "\n"
        + json.dumps({"task_id": "a?b", "task_data": {"value": 2}})
        + "\n",
    )
    with pytest.raises(judge.ConversionError, match="repeats task_id"):
        judge.convert(duplicate, judge.PARAMETERIZED, tmp_path / "scratch2")

    empty = tmp_path / "empty-parameterized"
    _write(empty / "instruction.template.md", "{{ task_data.value }}\n")
    _write(empty / "tasks.jsonl", "\n")
    with pytest.raises(judge.ConversionError, match="holds no task rows"):
        judge.convert(empty, judge.PARAMETERIZED, tmp_path / "scratch3")


def test_harbor_probe_errors_and_checks(modules, monkeypatch):
    probe = modules.harbor_probe
    monkeypatch.setattr(
        probe.importlib.util,
        "find_spec",
        lambda _name: (_ for _ in ()).throw(ImportError("broken package")),
    )
    runtime = probe.probe()
    assert runtime["harbor_importable"] is False

    monkeypatch.setattr(probe.importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr(
        probe.importlib.metadata,
        "version",
        lambda _name: (_ for _ in ()).throw(probe.importlib.metadata.PackageNotFoundError("harbor")),
    )
    runtime = probe.probe()
    assert runtime["harbor_version"] is None

    checks = probe.probe_checks({"harbor_importable": False, "harbor_version": None, "harbor_cli": None})
    assert [item.name for item in checks] == ["harbor", "harbor-cli"]
    assert checks[0].status == probe.FAIL
    assert checks[1].status == probe.WARN


def test_harbor_solve_errors_and_trial_results(tmp_path: Path, modules, monkeypatch):
    solve = modules.harbor_solve
    task = tmp_path / "task"
    task.mkdir()
    assert solve.TaskRun(task, None, None).completed is True
    assert solve.TaskRun(task, None, None).brief_error is None
    assert solve.TaskRun(task, None, "first\nerror failed here").brief_error == "error failed here"
    assert solve.TaskRun(task, None, "x" * 400).brief_error.endswith("...")
    assert solve.command(tmp_path, "task").endswith("harbor run -p task -a oracle")

    jobs_root = tmp_path / "jobs"
    jobs_root.mkdir()
    monkeypatch.setattr(solve.tempfile, "mkdtemp", lambda **kwargs: str(jobs_root / "run"))
    (jobs_root / "run").mkdir()
    monkeypatch.setattr(
        solve.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(subprocess.TimeoutExpired("harbor", 1)),
    )
    assert "did not finish" in solve.run_oracle("/harbor", task, tmp_path, jobs_root).error
    monkeypatch.setattr(
        solve.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("missing")),
    )
    assert "Cannot start Harbor" in solve.run_oracle("/harbor", task, tmp_path, jobs_root).error

    monkeypatch.setattr(
        solve.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=1, stdout="", stderr="no trial\nlast line"),
    )
    no_trial = solve.run_oracle("/harbor", task, tmp_path, jobs_root)
    assert "without recording a trial" in no_trial.error and "last line" in no_trial.error

    result_path = jobs_root / "run" / "solve" / "trial" / "result.json"
    _write(result_path, "{")
    bad_result = solve.run_oracle("/harbor", task, tmp_path, jobs_root)
    assert "Cannot read Harbor's trial result" in bad_result.error

    _write_json(result_path, {"exception_info": {"exception_type": "E", "exception_message": "boom"}})
    exception_run = solve.run_oracle("/harbor", task, tmp_path, jobs_root)
    assert exception_run.error == "E: boom"
    _write_json(result_path, {"verifier_result": {"rewards": {}}, "exception_info": None})
    no_reward = solve.run_oracle("/harbor", task, tmp_path, jobs_root)
    assert "without writing a reward" in no_reward.error
    _write_json(result_path, {"verifier_result": {"rewards": {"reward": 1}}, "exception_info": None})
    success = solve.run_oracle("/harbor", task, tmp_path, jobs_root)
    assert success.completed and success.rewards == {"reward": 1}


def test_harbor_explore_helpers_and_no_yaml_import(tmp_path: Path, modules, monkeypatch):
    explore = modules.harbor_explore
    repo = tmp_path / "repo"
    repo.mkdir()
    _write(repo / "ETHOS.md", "# Doctrine\n")
    scan = explore.scan_repository(repo)
    assert any(item.name == "ethos" and item.status == explore.PASS for item in scan.checks)

    assert explore._candidate(tmp_path / "missing.yaml") is None
    json_candidate = explore._candidate(
        _write_json(repo / "job.json", {"tasks": [{"path": "task"}]})
    )
    assert json_candidate is not None and json_candidate.parsed is True
    assert explore._candidate(_write_json(repo / "empty.json", [])) is None

    real_iterdir = Path.iterdir
    denied = repo / "denied"
    denied.mkdir()

    def deny(path: Path):
        if path == denied:
            raise OSError("denied")
        return real_iterdir(path)

    monkeypatch.setattr(Path, "iterdir", deny)
    assert explore._holds_only_tasks(denied, set()) is False
    assert explore._holds_files(denied) is False
    monkeypatch.undo()

    task = repo / "tasks" / "one"
    _write(
        task / "task.toml",
        'schema_version = "1.3"\n[metadata]\ncategory = "math"\ntags = ["a", ""]\n[task]\nkeywords = ["b"]\n',
    )
    assert explore._theme([task]) == {
        "categories": {"math": 1},
        "tags": {"a": 1},
        "keywords": {"b": 1},
    }
    digest, count = explore._fingerprint(repo, [], ("ETHOS.md", b"doctrine"), [tmp_path / "outside"])
    assert len(digest) == 64 and count == 1

    monkeypatch.undo()
    real_iterdir = Path.iterdir

    def deny_during_fingerprint(path: Path):
        if path == repo / "tasks":
            raise OSError("denied")
        return real_iterdir(path)

    monkeypatch.setattr(Path, "iterdir", deny_during_fingerprint)
    digest_after_denial, _ = explore._fingerprint(repo, [], None, [repo / "tasks"])
    assert len(digest_after_denial) == 64
    monkeypatch.undo()

    monkeypatch.setitem(sys.modules, "yaml", None)
    module_name = "coverage_harbor_explore_no_yaml"
    spec = importlib.util.spec_from_file_location(
        module_name,
        DISCOVER_SCRIPTS / "providers/harbor/_explore.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(module_name, None)
    assert module.yaml is None


def test_harbor_judge_validation_and_helper_branches(tmp_path: Path, modules, monkeypatch):
    harbor_judge = importlib.import_module("providers.harbor._judge")
    explore = modules.harbor_explore
    repo = tmp_path / "repo"
    repo.mkdir()
    config_path = _write(repo / "job.yaml", "datasets: []\n")

    invalid_candidate = explore.ConfigCandidate(path=config_path, data={"n_attempts": "bad"}, parsed=True)
    outcome = asyncio.run(harbor_judge.judge_config(invalid_candidate, repo))
    assert outcome.checks[0].status == harbor_judge.FAIL

    class BadConcurrency:
        def validate_agent_concurrency_limits(self):
            raise ValueError("bad concurrency")

    monkeypatch.setattr(harbor_judge.JobConfig, "model_validate", lambda data: BadConcurrency())
    outcome = asyncio.run(harbor_judge.judge_config(invalid_candidate, repo))
    assert "bad concurrency" in outcome.checks[0].message
    monkeypatch.undo()

    missing_compatibility = SimpleNamespace()
    monkeypatch.setattr(
        harbor_judge.JobConfig,
        "model_validate",
        lambda data: SimpleNamespace(validate_agent_concurrency_limits=lambda: None),
    )
    monkeypatch.setattr(
        harbor_judge,
        "_resolve",
        lambda config, outcome: _async_value(missing_compatibility),
    )
    monkeypatch.setattr(harbor_judge, "_check_agent", lambda config, outcome: None)
    monkeypatch.setattr(harbor_judge, "_check_backend", lambda config, outcome: None)
    monkeypatch.setattr(
        harbor_judge,
        "check_config_file",
        lambda path, root: harbor_judge._check("round-trip", harbor_judge.PASS, "ok"),
    )
    monkeypatch.setattr(harbor_judge, "_resolved_task_paths", lambda job: None)
    outcome = asyncio.run(harbor_judge.judge_config(invalid_candidate, repo))
    assert any(item.name == "compatibility" for item in outcome.checks)
    monkeypatch.undo()

    assert harbor_judge._resolved_task_paths(SimpleNamespace()) is None
    bad_task_config = SimpleNamespace(get_local_path=lambda: (_ for _ in ()).throw(ValueError("remote")))
    assert harbor_judge._resolved_task_paths(SimpleNamespace(_task_configs=[bad_task_config])) == []
    empty_outcome = harbor_judge.ValidationOutcome()
    assert harbor_judge._check_tasks([], empty_outcome) == []
    assert empty_outcome.checks[0].name == "tasks"

    dataset = SimpleNamespace(
        path=None,
        task_names=None,
        exclude_task_names=None,
        n_tasks=None,
    )
    coverage_outcome = harbor_judge.ValidationOutcome()
    harbor_judge._check_coverage(SimpleNamespace(datasets=[dataset]), [], coverage_outcome)
    assert coverage_outcome.checks[0].name == "coverage"

    empty_env = SimpleNamespace(env={}, type=None, import_path=None)
    dummy_config = SimpleNamespace(environment=empty_env, verifier=empty_env, agents=[])
    credential_outcome = harbor_judge.ValidationOutcome()
    harbor_judge._check_required_env_vars(dummy_config, [tmp_path / "not-a-task"], credential_outcome)
    assert credential_outcome.checks[0].name == "credentials"

    monkeypatch.setattr(
        harbor_judge.EnvironmentFactory,
        "run_preflight",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("no backend")),
    )
    backend = harbor_judge.backend_check()
    assert backend.status == harbor_judge.FAIL and "no backend" in backend.message

    monkeypatch.setattr(harbor_judge, "_harbor_executable", lambda: None)
    no_cli = harbor_judge.check_config_file(config_path, repo)
    assert no_cli.status == harbor_judge.WARN
    monkeypatch.setattr(harbor_judge, "_harbor_executable", lambda: "/fake/harbor")
    monkeypatch.setattr(
        harbor_judge.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("cannot run")),
    )
    failed_round_trip = harbor_judge.check_config_file(config_path, repo)
    assert failed_round_trip.status == harbor_judge.WARN
    monkeypatch.setattr(
        harbor_judge.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=1, stderr="bad config\n", stdout=""),
    )
    rejected = harbor_judge.check_config_file(config_path, repo)
    assert rejected.status == harbor_judge.FAIL and "bad config" in rejected.message

    sys.modules["coverage_dynamic_agent"] = SimpleNamespace(marker="old")
    monkeypatch.setattr(
        harbor_judge,
        "import_class",
        lambda import_path, label: SimpleNamespace(__name__="DynamicAgent"),
    )
    agent_outcome = harbor_judge.ValidationOutcome()
    harbor_judge._check_agent(
        SimpleNamespace(agents=[SimpleNamespace(import_path="coverage_dynamic_agent:Agent", name=None)]),
        agent_outcome,
    )
    assert agent_outcome.checks[0].status == harbor_judge.PASS
    assert sys.modules["coverage_dynamic_agent"].marker == "old"

    monkeypatch.setattr(
        harbor_judge,
        "import_class",
        lambda import_path, label: (_ for _ in ()).throw(RuntimeError("broken import")),
    )
    failure_outcome = harbor_judge.ValidationOutcome()
    harbor_judge._check_agent(
        SimpleNamespace(agents=[SimpleNamespace(import_path="broken.module:Agent", name=None)]),
        failure_outcome,
    )
    assert failure_outcome.checks[0].status == harbor_judge.FAIL


def _async_value(value):
    async def inner():
        return value

    return inner()


def test_discover_unproven_judge_datasets_and_manifests(tmp_path: Path, modules, monkeypatch):
    discover = modules.discover
    check = modules.checks.check
    observed = [check("observed", "repository", modules.checks.PASS, "ok")]
    assert discover._unproven(observed) == observed
    assert observed[0].proven is False

    harbor_judge = importlib.import_module("providers.harbor._judge")
    bad_task = tmp_path / "bad-task"
    _write(bad_task / "tests" / "test.sh", "#!/bin/sh\n")
    _write(bad_task / "tests" / "verifier.py", "def verify(*args): return 1\n")
    dataset = modules.harbor_explore.Dataset(path=tmp_path / "dataset", task_paths=[bad_task])
    entry = {"path": "dataset", "required_env_vars": [], "_checks": []}
    monkeypatch.setattr(
        harbor_judge,
        "backend_check",
        lambda *args, **kwargs: check("backend", "validation", modules.checks.PASS, "ok"),
    )
    monkeypatch.setattr(
        harbor_judge,
        "judge_tasks",
        lambda label, tasks: harbor_judge.ValidationOutcome(),
    )
    discover._judge_datasets([dataset], [entry], tmp_path)
    assert any(item.name == "gym-conversion" for item in entry["_checks"])
    assert entry["_judged"] is False

    repo = tmp_path / "repo"
    items = [
        modules.gym_explore.GymManifest(
            path=repo / "docs" / "one" / "manifest.yaml",
            name="one",
            kind="environment",
            domain=None,
            dataset_count=1,
        ),
        modules.gym_explore.GymManifest(
            path=repo / "benchmarks" / "two" / "manifest.yaml",
            name="two",
            kind="benchmark",
            domain=None,
            dataset_count=1,
            missing_data=("data/two.jsonl",),
        ),
        modules.gym_explore.GymManifest(
            path=repo / "environments" / "three" / "manifest.yaml",
            name="three",
            kind="environment",
            domain=None,
            dataset_count=1,
            missing_data=("data/three.jsonl",),
        ),
        modules.gym_explore.GymManifest(
            path=repo / "environments" / "good" / "manifest.yaml",
            name="good",
            kind="environment",
            domain=None,
            dataset_count=1,
            task_count=1,
        ),
    ]
    manifest_entries = [{"path": str(item.path)} for item in items]
    runtime = {"gym_available": True, "gym_version": "0.6.0", "gym_cli": "/gym"}
    monkeypatch.setattr(
        modules.gym_judge,
        "validate",
        lambda *args, **kwargs: modules.gym_judge.GymRun(report={}),
    )
    checks = discover._judge_manifests(items, manifest_entries, runtime, repo)
    assert manifest_entries[0]["judge"]["status"] == discover._SKIPPED
    assert "catalog" in manifest_entries[0]["judge"]["reason"]
    assert "gym eval prepare" in manifest_entries[1]["judge"]["reason"]
    assert "data files are missing" in manifest_entries[2]["judge"]["reason"]
    assert manifest_entries[3]["judge"]["status"] == discover._PASSED
    assert any(item.status == modules.checks.PASS for item in checks)


def test_discover_solve_branches_and_oracle_checks(tmp_path: Path, modules, monkeypatch):
    discover = modules.discover
    repo = tmp_path / "repo"
    task = repo / "dataset" / "one"
    _write(task / "solution" / "solve.sh", "#!/bin/sh\n")
    dataset = modules.harbor_explore.Dataset(path=repo / "dataset", task_paths=[task])

    base_entry = {"path": "dataset", "formats": {"harbor": 1}, "_judged": True, "_checks": []}
    runtime_unavailable = {"harbor_importable": False, "harbor_cli": None}
    discover._solve([dataset], [dict(base_entry)], [], [], runtime_unavailable, repo)

    not_judged = {**base_entry, "_checks": [], "_judged": False}
    discover._solve([dataset], [not_judged], [], [], {"harbor_importable": True, "harbor_cli": "/harbor"}, repo)

    no_cli = {**base_entry, "_checks": []}
    discover._solve([dataset], [no_cli], [], [], {"harbor_importable": True, "harbor_cli": None}, repo)

    ready = {**base_entry, "_checks": []}
    monkeypatch.setattr(
        modules.harbor_solve,
        "run_oracle",
        lambda harbor, current, root, jobs: modules.harbor_solve.TaskRun(current, {"reward": 0}, None),
    )
    checks = discover._solve(
        [dataset],
        [ready],
        [],
        [],
        {"harbor_importable": True, "harbor_cli": "/harbor"},
        repo,
    )
    assert ready["solve"]["status"] == discover._PASSED
    assert any(item.name == "solve-reward" for item in ready["_checks"])

    failed = modules.harbor_solve.TaskRun(task, None, "failed")
    oracle_checks = discover._oracle_checks("dataset", [failed], repo)
    assert oracle_checks[0].status == modules.checks.FAIL

    assert discover._display(Path("relative/path"), repo) == "relative/path"
    assert discover._display(tmp_path / "outside", repo) == (tmp_path / "outside").as_posix()


def test_discover_main_early_and_gym_only_paths(tmp_path: Path, modules, monkeypatch, capsys):
    discover = modules.discover
    harbor_probe = modules.harbor_probe
    gym_probe = modules.gym_probe

    monkeypatch.setattr(discover, "_MIN_PYTHON", (99, 0))
    assert asyncio.run(discover._main(["--repo", str(tmp_path)])) == 1
    assert json.loads(capsys.readouterr().out)["error"].startswith("Discovery needs Python")
    monkeypatch.undo()

    harbor_runtime = {
        "python": "3.13.0",
        "harbor_importable": False,
        "harbor_version": None,
        "harbor_cli": None,
    }
    gym_runtime = {
        "gym_available": False,
        "gym_version": None,
        "gym_cli": None,
    }
    monkeypatch.setattr(harbor_probe, "probe", lambda: harbor_runtime)
    monkeypatch.setattr(gym_probe, "probe", lambda: gym_runtime)
    assert asyncio.run(discover._main(["--repo", str(tmp_path)])) == 1
    early = json.loads(capsys.readouterr().out)
    assert early["phases"]["probe"] == "invalid"

    repo = tmp_path / "gym-repo"
    manifest_path = _write(
        repo / "environments" / "fixture" / "manifest.yaml",
        "name: fixture\nkind: environment\ndatasets:\n  - jsonl_fpath: data.jsonl\n",
    )
    _write(repo / "data.jsonl", '{"row": 1}\n')
    candidate = modules.harbor_explore.ConfigCandidate(
        path=manifest_path,
        data={"name": "fixture", "kind": "environment", "datasets": [{"jsonl_fpath": "data.jsonl"}]},
        parsed=True,
    )
    scan = modules.harbor_explore.RepositoryScan(
        configs=[],
        excluded_configs=[candidate],
        datasets=[],
        task_paths=[],
        ethos_path=None,
        fingerprint="0" * 64,
        input_file_count=1,
        checks=[],
    )
    monkeypatch.setattr(discover, "scan_repository", lambda *args, **kwargs: scan)
    monkeypatch.setattr(
        gym_probe,
        "probe",
        lambda: {"gym_available": True, "gym_version": "0.6.0", "gym_cli": "/gym"},
    )
    monkeypatch.setattr(
        modules.gym_judge,
        "validate",
        lambda *args, **kwargs: modules.gym_judge.GymRun(report={}),
    )
    monkeypatch.setattr(
        modules.gym_solve,
        "run_fixture",
        lambda *args, **kwargs: SimpleNamespace(completed=False, error="boom"),
    )
    monkeypatch.setattr(modules.gym_solve, "cases", lambda run: [])
    monkeypatch.setattr(modules.gym_solve, "command", lambda *args: "gym env test fixture")
    monkeypatch.setattr(
        discover._other_evals,
        "find",
        lambda *args, **kwargs: ([], {"files_scanned": 1, "complete": True}),
    )
    assert asyncio.run(discover._main(["--repo", str(repo)])) == 1
    gym_report = json.loads(capsys.readouterr().out)
    assert gym_report["phases"]["solve"] == "invalid"
    assert "harbor" not in {item["name"] for item in gym_report["checks"]}
    assert "harbor-cli" not in {item["name"] for item in gym_report["checks"]}

    repo_with_harbor = tmp_path / "harbor-repo"
    config_path = _write(
        repo_with_harbor / "harbor-job.yaml",
        "datasets:\n  - path: ./dataset\n",
    )
    harbor_candidate = modules.harbor_explore.ConfigCandidate(
        path=config_path,
        data={"datasets": [{"path": "./dataset"}]},
        parsed=True,
    )
    unproven_scan = modules.harbor_explore.RepositoryScan(
        configs=[harbor_candidate],
        excluded_configs=[],
        datasets=[],
        task_paths=[],
        ethos_path=None,
        fingerprint="1" * 64,
        input_file_count=1,
        checks=[modules.checks.check("config", "repository", modules.checks.PASS, "found")],
    )
    monkeypatch.setattr(discover, "scan_repository", lambda *args, **kwargs: unproven_scan)
    assert asyncio.run(discover._main(["--repo", str(repo_with_harbor)])) == 1
    unproven_report = json.loads(capsys.readouterr().out)
    assert unproven_report["proven"] is False
    assert unproven_report["configs"][0]["runnable"] is False


def test_other_evals_find_candidate_walks_and_truncation(tmp_path: Path, modules, monkeypatch):
    other = modules.other_evals
    repo = tmp_path / "repo"
    code = _write(repo / "evals" / "check_eval.py", "import opentelemetry\n")
    _write(repo / "traces" / "run.py", "mlflow.trace(fn)\n")
    _write(repo / "data" / "traj.json", '{"schema_version": "ATIF-v1"}\n')
    _write(repo / "owned" / "ignored.py", "import opentelemetry\n")
    _write(repo / "node_modules" / "ignored.py", "import opentelemetry\n")
    _write(repo / "readme.txt", "eval\n")
    (repo / "folder.py").mkdir()
    (repo / "link.py").symlink_to(code)

    with monkeypatch.context() as scoped:
        scoped.setattr(other, "_git_files", lambda _root: None)
        discovered = list(other._candidate_files(repo))
    assert discovered == sorted(
        [
            code,
            repo / "traces" / "run.py",
            repo / "data" / "traj.json",
            repo / "owned" / "ignored.py",
        ]
    )

    with monkeypatch.context() as scoped:
        scoped.setattr(
            other,
            "_git_files",
            lambda _root: [code, repo / "readme.txt", repo / "link.py", repo / "folder.py"],
        )
        assert list(other._candidate_files(repo)) == [code]

    with monkeypatch.context() as scoped:
        scoped.setattr(
            other.subprocess,
            "run",
            lambda *args, **kwargs: SimpleNamespace(
                returncode=0,
                stdout=b"src/eval.py\0node_modules/dep.py\0cache/file.py\0\0",
            ),
        )
        assert other._git_files(repo) == [repo / "src" / "eval.py"]
        scoped.setattr(
            other.subprocess,
            "run",
            lambda *args, **kwargs: SimpleNamespace(returncode=2, stdout=b""),
        )
        assert other._git_files(repo) is None

    assert other._is_owned(repo / "child", {repo / "child"}, repo) is True
    assert other._is_owned(repo / "child", set(), repo) is False

    with monkeypatch.context() as scoped:
        scoped.setattr(other, "_git_files", lambda _root: None)
        candidates, scan = other.find(repo, [repo / "owned"])
    by_path = {candidate["path"]: candidate for candidate in candidates}
    assert set(by_path) == {"data", "evals", "traces"}
    assert by_path["evals"] == {
        "path": "evals",
        "signals": ["eval-named file", "imports OpenTelemetry"],
        "files": ["check_eval.py"],
    }
    assert by_path["traces"]["signals"] == ["uses MLflow tracing"]
    assert by_path["data"]["signals"] == ["holds ATIF trajectories"]
    assert scan == {"files_scanned": 3, "complete": True}
    assert other._signals(repo / "readme.txt") == set()

    with monkeypatch.context() as scoped:
        scoped.setattr(other, "_git_files", lambda _root: None)
        scoped.setattr(other, "_MAX_FILES", 1)
        truncated, scan = other.find(repo, [])
    assert len(truncated) == 1
    assert scan == {"files_scanned": 1, "complete": False}


def test_gym_explore_runtime_solve_and_judge_helpers(tmp_path: Path, modules, monkeypatch):
    explore = modules.gym_explore
    probe = modules.gym_probe
    solve = modules.gym_solve
    judge = modules.gym_judge

    manifest_path = tmp_path / "manifest.yaml"
    assert explore.is_manifest(
        explore.ConfigCandidate(path=manifest_path, data={"integration_profile": {}}, parsed=True)
    )
    assert explore.is_manifest(
        explore.ConfigCandidate(
            path=manifest_path,
            data={"datasets": [{"jsonl_fpath": "data.jsonl"}]},
            parsed=True,
        )
    )
    assert not explore.is_manifest(
        explore.ConfigCandidate(path=manifest_path, data={"datasets": [{"path": "data"}]}, parsed=True)
    )
    _write(manifest_path, "datasets:\n  - jsonl_fpath: data.jsonl\n")
    assert explore.is_manifest(explore.ConfigCandidate(path=manifest_path, data={}, parsed=False))
    _write(manifest_path, "name: not-a-manifest\n")
    assert not explore.is_manifest(explore.ConfigCandidate(path=manifest_path, data={}, parsed=False))

    assert explore.is_environments_root(tmp_path / "environments")
    assert not explore.is_environments_root(tmp_path / "other")
    verifier_task = tmp_path / "verifier-task"
    _write(verifier_task / "tests" / "verifier.py", "def verify(): return 1\n")
    assert explore.extension_kind(verifier_task) == explore.PYTHON_VERIFIER
    plain_task = tmp_path / "plain-task"
    plain_task.mkdir()
    assert explore.extension_kind(plain_task) is None

    bin_dir = tmp_path / "venv"
    bin_dir.mkdir()
    (bin_dir / "gym").write_text("#!/bin/sh\n", encoding="utf-8")
    with monkeypatch.context() as scoped:
        scoped.setattr(probe, "sys", SimpleNamespace(executable=str(bin_dir / "python")))
        scoped.setattr(probe, "_version", lambda _cli: "0.6.1")
        runtime = probe.probe()
    assert runtime == {
        "gym_available": True,
        "gym_version": "0.6.1",
        "gym_cli": str(bin_dir / "gym"),
    }

    with monkeypatch.context() as scoped:
        scoped.setattr(probe, "sys", SimpleNamespace(executable=str(tmp_path / "other" / "python")))
        scoped.setattr(probe.shutil, "which", lambda _name: "/usr/bin/gym")
        scoped.setattr(probe, "_version", lambda _cli: "0.5.0")
        runtime = probe.probe()
    assert runtime == {
        "gym_available": False,
        "gym_version": "0.5.0",
        "gym_cli": "/usr/bin/gym",
    }

    with monkeypatch.context() as scoped:
        scoped.setattr(probe, "sys", SimpleNamespace(executable=str(tmp_path / "empty" / "python")))
        scoped.setattr(probe.shutil, "which", lambda _name: None)
        scoped.setattr(probe, "_version", lambda _cli: pytest.fail("version must not run without a CLI"))
        runtime = probe.probe()
    assert runtime == {"gym_available": False, "gym_version": None, "gym_cli": None}

    with monkeypatch.context() as scoped:
        scoped.setattr(
            probe.subprocess,
            "run",
            lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="NeMo Gym v0.6.2\n"),
        )
        assert probe._version("/gym") == "0.6.2"
        scoped.setattr(
            probe.subprocess,
            "run",
            lambda *args, **kwargs: SimpleNamespace(returncode=1, stdout="NeMo Gym v0.6.2\n"),
        )
        assert probe._version("/gym") is None
    assert probe._parse("1.2.3") == (1, 2, 3)
    assert probe.is_available({"gym_available": True}) is True
    assert probe.is_available({"gym_available": False}) is False
    assert probe.unavailable_reason({"gym_version": "0.5.0"}) == "NeMo Gym 0.5.0 is older than 0.6.0."
    assert (
        probe.probe_checks(
            {"gym_available": False, "gym_version": "0.5.0", "gym_cli": None},
            report_missing=False,
        )
        == []
    )

    assert solve.command(Path("/repo"), "demo", "environment") == "cd /repo && gym env test demo --kind environment"
    captured: dict[str, object] = {}

    def fake_run_gym(gym: str, args: list[str], repo_root: Path):
        captured.update(gym=gym, args=args, repo_root=repo_root)
        return solve.GymRun(report={"cases": [{"case": "one"}]})

    with monkeypatch.context() as scoped:
        scoped.setattr(solve, "run_gym", fake_run_gym)
        fixture_run = solve.run_fixture("/gym", "demo", "benchmark", Path("/repo"))
    assert captured == {
        "gym": "/gym",
        "args": ["env", "test", "demo", "--kind", "benchmark", "--json"],
        "repo_root": Path("/repo"),
    }
    assert solve.cases(fixture_run) == [{"case": "one"}]
    assert solve.cases(solve.GymRun(report={"cases": "not-a-list"})) == []
    assert solve.cases(solve.GymRun(report=None)) == []

    with monkeypatch.context() as scoped:
        scoped.setattr(
            judge,
            "run_gym",
            lambda gym, args, repo: (captured.update(validate=(gym, args, repo)) or judge.GymRun(report={"ok": True})),
        )
        validated = judge.validate("/gym", "demo", "environment", Path("/repo"))
    assert validated.report == {"ok": True}
    assert captured["validate"] == (
        "/gym",
        ["env", "validate", "demo", "--kind", "environment", "--json"],
        Path("/repo"),
    )
    assert judge.validate_command(Path("/repo"), "demo", "environment") == (
        "cd /repo && gym env validate demo --kind environment"
    )

    with monkeypatch.context() as scoped:
        scoped.setattr(
            judge.subprocess,
            "run",
            lambda *args, **kwargs: SimpleNamespace(
                returncode=0,
                stdout='log line\n{"cases":[1, 2]}\n',
                stderr="",
            ),
        )
        parsed = judge.run_gym("/gym", ["env", "test", "demo", "--json"], tmp_path)
    assert parsed.completed and parsed.report == {"cases": [1, 2]}

    with monkeypatch.context() as scoped:
        scoped.setattr(judge.json, "loads", lambda _text: [])
        scoped.setattr(
            judge.subprocess,
            "run",
            lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout='{"cases":[]}\n', stderr=""),
        )
        non_object = judge.run_gym("/gym", ["env", "validate", "demo"], tmp_path)
    assert "printed no JSON report" in non_object.error

    task_dir = tmp_path / "source-task"
    task_dir.mkdir()
    _write(task_dir / "task.toml", '[environment]\nworkdir = "/workspace"\n')
    _write(task_dir / "tests" / "verifier.py", "def verify(): return 1\n")
    assert judge._workdir(task_dir) == "/workspace"
    _write(task_dir / "task.toml", "[environment]\nworkdir = 7\n")
    assert judge._workdir(task_dir) == ""
    _write(task_dir / "task.toml", 'schema_version = "1.0"\n')
    assert judge._workdir(task_dir) == ""

    converted = judge.convert(task_dir, explore.PYTHON_VERIFIER, tmp_path / "scratch")
    assert [item.name for item in converted] == ["source-task"]
    launcher = (converted[0].path / "tests" / "test.sh").read_text(encoding="utf-8")
    assert "workdir='/workspace'" not in launcher
    assert "pathlib.Path('' or os.getcwd())" in launcher


def test_harbor_probe_available_and_render_helpers(modules):
    probe = modules.harbor_probe
    renderer = modules.render_report

    checks = probe.probe_checks(
        {"harbor_importable": True, "harbor_version": "0.21.0", "harbor_cli": "/bin/harbor"}
    )
    assert [item.name for item in checks] == ["harbor"]
    assert checks[0].status == probe.PASS
    assert "0.21.0" in checks[0].message
    unknown_version = probe.probe_checks(
        {"harbor_importable": True, "harbor_version": None, "harbor_cli": None}
    )
    assert "Harbor ?" in unknown_version[0].message
    assert [item.name for item in unknown_version] == ["harbor", "harbor-cli"]
    assert probe.is_available({"harbor_importable": True}) is True
    assert probe.is_available({"harbor_importable": False}) is False

    assert renderer._judge_cell({"judge": {"status": "skipped", "reason": "data missing"}}) == (
        "Skipped: data missing"
    )
    assert renderer._judge_cell({"judge": {"status": "skipped"}}) == "Not run"
    assert renderer._solve_cell({}) == "Not run"
    assert renderer._solve_cell({"solve": {"status": "skipped", "reason": "no solution"}}) == (
        "Skipped: no solution"
    )
    assert renderer._solve_cell({"solve": {"status": "skipped"}}) == "Skipped"
    assert renderer._solve_cell({"solve": {"status": "passed"}}) == "Verifier ran"

    assert renderer._partial_scan_note({"other_eval_scan": {"complete": False, "files_scanned": 1234}}) == (
        " I stopped looking after 1,234 files, so there may be more."
    )
    note = renderer._other_evals_note(
        {
            "other_eval_candidates": [{"path": "one"}, {"path": "two"}],
            "other_eval_scan": {"complete": False, "files_scanned": 2},
        }
    )
    assert "`one`, `two`" in note and "1,234" not in note and "2 files" in note
    assert renderer._other_evals_note({}) == ""
    assert renderer._with_note("body", {}) == "body"
    assert renderer._with_note("body", {"other_eval_candidates": [{"path": "one"}]}).startswith(
        "body\n\nI also found"
    )
    assert renderer._units_noun([{}], [{}]) == "configurations and datasets"
    assert renderer._units_noun([{}], []) == "configurations"
    assert renderer._units_noun([], [{}]) == "datasets"
    assert renderer._plural(1, "task") == "1 task"
    assert renderer._plural(2, "task") == "2 tasks"

    docker_failure = {
        "checks": [
            {
                "name": "backend",
                "status": "fail",
                "severity": "required",
                "message": "Docker daemon unavailable",
            }
        ]
    }
    assert renderer._docker_failed(docker_failure) is True
    assert renderer._docker_failed({"checks": []}) is False
    assert "Launch Docker" in renderer._action({"name": "backend", "message": "docker not running"})
    assert renderer._action({"name": "resolution"}) == (
        "Check the dataset paths and job settings in the affected configuration, then rerun the readiness check."
    )
    assert renderer._action({"name": "unlisted"}) == (
        "Review the diagnostic details below and resolve the reported problem before checking again."
    )
    assert renderer._harbor_setup_guidance(
        {"runtime": {"harbor_importable": True}}
    ) == ""
    cli_missing = renderer._harbor_setup_guidance(
        {"runtime": {"harbor_importable": False, "harbor_cli": "/bin/harbor"}}
    )
    assert "A Harbor command was found" in cli_missing

    assert renderer._phase_detail("probe", "skipped", {}) == "N/A"
    assert renderer._phase_detail("probe", "valid", {"runtime": {"harbor_importable": True, "gym_available": True}}) == (
        "found Harbor and NeMo Gym installed"
    )
    assert renderer._phase_detail("explore", "valid", {"task_count": 1, "gym_manifests": [{"task_count": 2}]}) == (
        "found 3 tasks"
    )
    no_tasks = renderer._phase_detail(
        "explore",
        "valid",
        {"configs": [{}], "gym_manifests": [{}]},
    )
    assert no_tasks == "found 1 config and 1 Gym manifest but no tasks"
    assert renderer._phase_detail("judge", "valid", docker_failure) == "the Docker preflight check failed"

    proven_report = {
        "proven": True,
        "configs": [{"runnable": True}, {"runnable": False}],
        "datasets": [
            {
                "checks": [
                    {"name": "solve", "status": "fail", "severity": "required", "group": "solve"}
                ]
            },
            {
                "checks": [
                    {"name": "schema", "status": "fail", "severity": "required", "group": "validation"}
                ]
            },
        ],
        "gym_manifests": [
            {"judge": {"status": "passed"}},
            {"judge": {"status": "failed"}},
            {"judge": {"status": "blocked"}},
            {"judge": {"status": "skipped"}},
        ],
    }
    assert renderer._judge_verdicts(proven_report) == {
        "Harbor": [True, False, True, False],
        "Gym": [True, False, False],
    }
    assert renderer._judge_verdicts(
        {"proven": False, "gym_manifests": [{"judge": {"status": "passed"}}]}
    ) == {"Harbor": [], "Gym": [True]}
    assert "validated 1 Harbor eval, but 1 Harbor eval could not be validated" in renderer._phase_detail(
        "judge",
        "valid",
        {
            "proven": True,
            "configs": [{"runnable": True}, {"runnable": False}],
            "datasets": [],
            "gym_manifests": [],
        },
    )
    assert "1 Harbor eval could not be validated" in renderer._phase_detail(
        "judge",
        "valid",
        {"proven": True, "configs": [{"runnable": False}], "datasets": []},
    )
    assert renderer._phase_detail("unknown", "valid", {}) == ""


def test_gym_and_harbor_readiness_text_branches(modules):
    renderer = modules.render_report

    one_blocked = renderer._gym_readiness(
        {}, [{"path": "one", "judge": {"status": "blocked", "reason": "missing Gym"}}]
    )
    assert "I could not check it: missing Gym" in one_blocked
    two_blocked = renderer._gym_readiness(
        {},
        [
            {"path": "one", "judge": {"status": "blocked"}},
            {"path": "two", "judge": {"status": "blocked"}},
        ],
    )
    assert "I could not check them: NeMo Gym is not available." in two_blocked
    unchecked = renderer._gym_readiness({}, [{"path": "one", "judge": {"status": "skipped"}}])
    assert "I could not check any of them" in unchecked
    all_ran = renderer._gym_readiness(
        {},
        [{"path": "one", "judge": {"status": "passed"}, "solve": {"status": "passed"}}],
    )
    assert "validated 1 of the 1" in all_ran
    assert "; all ran." in all_ran

    ready_config = {"path": "job.yaml", "runnable": True}
    blocked_config = {"path": "blocked.yaml", "runnable": False}
    ready_dataset = {"path": "dataset", "runnable": True, "run_command": "harbor run -p dataset -a agent"}

    runnable = renderer._readiness(
        {"run_command": "cd /repo && harbor job start -c job.yaml"},
        [ready_config],
        [],
    )
    assert "Run the evals with:" in runnable
    both_ready = renderer._readiness({"checks": []}, [ready_config], [ready_dataset])
    assert "Each discovered config is ready" in both_ready
    assert "Each dataset runs directly by path" in both_ready
    partial = renderer._readiness({"checks": []}, [ready_config, blocked_config], [])
    assert "1 of 2 configurations are ready" in partial
    assert "For the blocked ones:" in partial
    docker_blocked = renderer._readiness(
        {
            "checks": [
                {
                    "name": "backend",
                    "status": "fail",
                    "severity": "required",
                    "message": "Docker daemon unavailable",
                }
            ]
        },
        [blocked_config],
        [],
    )
    assert "could not verify readiness because the Docker preflight check failed" in docker_blocked
    assert "Launch Docker" in docker_blocked
    no_ready = renderer._readiness(
        {
            "checks": [
                {"name": "resolution", "status": "fail", "severity": "required", "message": "bad"},
                {"name": "resolution", "status": "fail", "severity": "required", "message": "bad"},
                {"name": "gym-unavailable", "status": "fail", "severity": "required", "message": "no gym"},
            ]
        },
        [blocked_config],
        [],
    )
    assert "none of the 1 configurations is ready to run yet" in no_ready
    assert no_ready.count("Check the dataset paths") == 1
    assert "no gym" not in no_ready


def test_render_summary_branches(modules):
    renderer = modules.render_report

    error_summary = renderer.render_summary({"error": "broken", "hint": "fix it"})
    assert "I could not inspect" in error_summary and "fix it" in error_summary
    no_hint = renderer.render_summary({"error": "broken"})
    assert no_hint.endswith("broken")

    installed_none = renderer.render_summary(
        {
            "phases": {"probe": "valid"},
            "runtime": {"harbor_importable": True, "gym_available": True},
            "other_eval_candidates": [{"path": "other/eval.py"}],
        }
    )
    assert "Harbor and NeMo Gym installed" in installed_none
    assert "other/eval.py" in installed_none

    gym_only = renderer.render_summary(
        {
            "phases": {"probe": "valid", "explore": "valid", "judge": "valid", "solve": "valid"},
            "proven": False,
            "gym_manifests": [
                {"path": "env/manifest.yaml", "judge": {"status": "passed"}, "solve": {"status": "passed"}}
            ],
        }
    )
    assert "validated 1 of the 1" in gym_only

    unproven_with_setup = renderer.render_summary(
        {
            "phases": {"probe": "valid", "judge": "invalid"},
            "proven": False,
            "runtime": {"harbor_importable": False, "harbor_cli": None},
            "configs": [{"path": "job.yaml", "runnable": False}],
        }
    )
    assert "readiness has not been checked" in unproven_with_setup
    assert "Harbor is unavailable" in unproven_with_setup

    unproven_with_manifest = renderer.render_summary(
        {
            "phases": {"probe": "valid", "judge": "invalid"},
            "proven": False,
            "runtime": {"harbor_importable": True},
            "configs": [{"path": "job.yaml", "runnable": False}],
            "gym_manifests": [{"path": "env/manifest.yaml", "judge": {"status": "passed"}}],
        }
    )
    assert "Use the Python environment" in unproven_with_manifest
    assert "NeMo Gym validated" in unproven_with_manifest

    proven = renderer.render_summary(
        {
            "phases": {"probe": "valid", "judge": "valid", "solve": "valid"},
            "proven": True,
            "configs": [{"path": "job.yaml", "runnable": True}],
            "datasets": [],
            "run_command": "cd /repo && harbor job start -c job.yaml",
            "gym_manifests": [{"path": "env/manifest.yaml", "judge": {"status": "passed"}}],
        }
    )
    assert "and they are ready to run" in proven
    assert "NeMo Gym validated" in proven


def test_render_report_tables_diagnostics_evidence_and_main(tmp_path: Path, modules, monkeypatch, capsys):
    renderer = modules.render_report
    report = {
        "phases": {
            "probe": "valid",
            "explore": "valid",
            "judge": "invalid",
            "solve": "valid",
        },
        "proven": True,
        "runnable": False,
        "configs": [
            {
                "path": "job.yaml",
                "runnable": True,
                "required_env_vars": [{"name": "TOKEN"}, {"name": "KEY"}],
                "checks": [{"name": "credentials", "status": "pass"}],
            },
            {"path": "blocked.yaml", "runnable": False, "checks": []},
        ],
        "datasets": [
            {
                "path": "dataset",
                "formats": {},
                "task_count": 1,
                "runnable": True,
                "theme": {},
                "solve": {"status": "passed", "results": [{"task": "t"}]},
                "checks": [
                    {
                        "name": "resolution",
                        "status": "fail",
                        "severity": "required",
                        "message": "bad path",
                        "hint": "fix it",
                    }
                ],
            }
        ],
        "task_count": 1,
        "gym_manifests": [
            {
                "path": "env/manifest.yaml",
                "kind": "environment",
                "domain": "math",
                "task_count": 2,
                "missing_data": [],
                "judge": {"status": "passed"},
                "solve": {"status": "passed", "results": [{"cases": []}]},
            },
            {
                "path": "bench/manifest.yaml",
                "kind": None,
                "domain": None,
                "task_count": 0,
                "missing_data": ["data.jsonl"],
                "judge": {"status": "failed", "reason": "bad"},
                "solve": {"status": "failed"},
            },
        ],
        "other_eval_candidates": [
            {"path": "scripts/eval.py", "signals": ["eval-named file"], "files": ["eval.py"]}
        ],
        "other_eval_scan": {"files_scanned": 1234, "complete": False},
        "checks": [
            {
                "name": "backend",
                "status": "fail",
                "severity": "required",
                "message": "Docker not ready",
                "hint": "start docker",
            },
            {
                "name": "resolution",
                "status": "fail",
                "severity": "required",
                "message": "bad path",
                "hint": "fix it",
            },
            {
                "name": "warn-check",
                "status": "warn",
                "severity": "advisory",
                "message": "heads up",
                "hint": "consider",
            },
            {
                "name": "fail-advisory",
                "status": "fail",
                "severity": "advisory",
                "message": "note",
            },
        ],
    }
    rendered = renderer.render_report(report, evidence='{"raw": true}')
    assert "# Eval Discovery" in rendered
    assert "| `job.yaml` | Ready | `TOKEN`, `KEY` |" in rendered
    assert "| `blocked.yaml` | Blocked | Not checked |" in rendered
    assert "| `dataset` |  | 1 | Ready | Ran 1 sampled | None declared |" in rendered
    assert "Found 1 task in 1 dataset on disk." in rendered
    assert "| `env/manifest.yaml` | environment | math | 2 " in rendered
    assert "| `bench/manifest.yaml` | Unknown | None declared | 0 (data missing) " in rendered
    assert "## Other Possible Evals" in rendered
    assert "- `scripts/eval.py`: eval-named file (eval.py)" in rendered
    assert "I stopped looking after 1,234 files" in rendered
    assert "## Diagnostic Details" in rendered
    assert "- `backend`: Docker not ready" in rendered
    assert "  Hint: start docker" in rendered
    assert "  Affects: `dataset`" in rendered
    assert rendered.count("- `resolution`: bad path") == 1
    assert "## Advisories" in rendered
    assert "- `warn-check`: heads up" in rendered
    assert "- `fail-advisory`: note" in rendered
    assert '{"raw": true}' in rendered

    unchecked = renderer.render_report(
        {
            "phases": {"probe": "valid", "explore": "valid", "judge": "skipped", "solve": "skipped"},
            "proven": False,
            "configs": [{"path": "job.yaml", "runnable": False, "checks": []}],
            "datasets": [
                {
                    "path": "dataset",
                    "formats": {},
                    "task_count": 1,
                    "runnable": False,
                    "theme": {},
                    "checks": [],
                }
            ],
            "task_count": 1,
        }
    )
    assert "| `job.yaml` | Not checked | Not checked |" in unchecked
    assert "| `dataset` |  | 1 | Not checked | Not run | None declared |" in unchecked
    assert "## Diagnostic Details" not in unchecked

    error_markdown = renderer.render_report({"error": "boom"})
    assert "I could not inspect this repository." in error_markdown
    assert "## Evidence JSON" in error_markdown

    report_path = _write_json(tmp_path / "report.json", {"phases": {}, "checks": [], "runnable": False, "runtime": {}})
    assert renderer.main([str(report_path)]) == 0
    file_output = capsys.readouterr().out
    assert "# Eval Discovery" in file_output
    assert '"phases"' in file_output

    monkeypatch.setattr(renderer.sys, "stdin", io.StringIO(json.dumps({"phases": {}, "runtime": {}})))
    assert renderer.main(["--summary"]) == 0
    assert "It doesn't look like you have any evals" in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["render_report.py", str(report_path)])
    with pytest.raises(SystemExit) as exited:
        runpy.run_path(str(DISCOVER_SCRIPTS / "render_report.py"), run_name="__main__")
    assert exited.value.code == 0
    assert "# Eval Discovery" in capsys.readouterr().out


def test_harbor_judge_evict_module_tree_removes_new_modules(modules, monkeypatch):
    harbor_judge = importlib.import_module("providers.harbor._judge")
    prefix = "coverage_new_pkg"
    for name in list(sys.modules):
        if name == prefix or name.startswith(f"{prefix}."):
            monkeypatch.delitem(sys.modules, name)

    with harbor_judge._evict_module_tree(f"{prefix}:Agent"):
        sys.modules[prefix] = SimpleNamespace()
        sys.modules[f"{prefix}.child"] = SimpleNamespace()

    assert prefix not in sys.modules
    assert f"{prefix}.child" not in sys.modules

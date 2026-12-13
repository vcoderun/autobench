from __future__ import annotations

import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from autobench import (
    RECORD_VERSION,
    BenchmarkPlan,
    Case,
    EnvironmentMetadata,
    EvaluationStatus,
    ExperimentRecord,
    ExperimentResult,
    RecordingError,
    RunContext,
    RunResult,
    RunStatus,
    TaskResult,
    TaskStatus,
    Variant,
    build_report,
    export_summary_yaml,
    load_experiment_record,
    load_run_record,
    record_experiment,
    replay_experiment,
    run_record_from_result,
)
from autobench.cli import cli
from autobench.io import dump_yaml, load_yaml
from autobench.protocol import CapturePolicy
from autobench.records import compact
from autobench.records.files import build_manifest
from autobench.records.references import transform_trace
from autobench.records.values import CONTENT_PATH, read_values, write_values
from autobench.records.views import (
    experiment_record_to_yaml_view,
    manifest_to_yaml_view,
    run_record_payload_from_yaml_view,
    run_record_to_yaml_view,
)
from autobench.reports.exporting import export_runs_csv

RUN_PATH = "cases/a/v/run.yaml"
PROMPT = "system-" + "p" * 300


def _run(case: str, turns: int) -> RunResult:
    ctx = RunContext(
        experiment_id="experiment",
        benchmark_id="agent",
        run_id=case,
        case=Case(id=case),
        variant=Variant(id="v"),
        capture_policy=CapturePolicy.full(max_inline_bytes=1_000_000),
    )
    ctx.metric("quality", 0.75)
    history = []
    for turn in range(turns):
        history.append(
            {
                "content": f"message-{turn:04}-" + "m" * 300,
                "output": f"tool-{turn:04}-" + "t" * 300,
                "encrypted_content": f"reasoning-{turn:04}-" + "r" * 300,
            }
        )
        ctx.event(
            "request",
            {
                "system": PROMPT,
                "messages": list(history),
                "tools": [{"description": "description-" + "d" * 300}],
                "schema": {"title": "schema-" + "s" * 300},
            },
        )
    output = {"answer": {"$blob": "0" * 64}}
    return RunResult(
        experiment_id="experiment",
        benchmark_id="agent",
        run_id=case,
        case_id=case,
        variant_id="v",
        case=ctx.case,
        status=RunStatus.PASSED,
        evaluation_status=EvaluationStatus.PASSED,
        task_result=TaskResult(
            output=output,
            status=TaskStatus.PASSED,
            observations=list(ctx.observations),
            spans=list(ctx.spans),
        ),
        trace=ctx.finalize(output=output),
    )


def _result(turns: int) -> ExperimentResult:
    return ExperimentResult(
        experiment_id="experiment",
        benchmark_id="agent",
        runs=[_run("a", turns), _run("b", turns)],
        plan=BenchmarkPlan(
            benchmark_id="agent",
            case_ids=("a", "b"),
            case_count=2,
            variant_count=1,
            planned_run_count=2,
        ),
        environment=EnvironmentMetadata(python_version="3.11", platform="test", cwd="."),
    )


def _legacy(root: Path, version: int) -> None:
    result = _result(2)
    experiment = ExperimentRecord(
        record_version=version,
        experiment_id="experiment",
        benchmark_id="agent",
        plan=result.plan,
        environment=result.environment,
        run_count=2,
        passed_count=2,
        failed_count=0,
        errored_count=0,
        skipped_count=0,
        run_paths=(RUN_PATH, "cases/b/v/run.yaml"),
        manifest_path="manifest.yaml" if version == 7 else None,
    )
    for run, path in zip(result.runs, experiment.run_paths, strict=True):
        record = run_record_from_result(
            run,
            root_dir=root,
            artifacts_dir=root / "artifacts",
            trace_inline_limit_bytes=1 if run.case_id == "a" else 100000,
        )
        view = run_record_to_yaml_view(record.model_copy(update={"record_version": version}))
        if version < 7:
            del view["metrics"]["events"]["request"]["value"]
        (root / path).parent.mkdir(parents=True)
        dump_yaml(view, root / path)
    dump_yaml(experiment_record_to_yaml_view(experiment), root / "experiment.yaml")
    if experiment.manifest_path:
        manifest = build_manifest(root, experiment_id="experiment", targets={})
        dump_yaml(manifest_to_yaml_view(manifest), root / experiment.manifest_path)


@pytest.mark.parametrize("version", range(1, 8))
def test_legacy_golden(tmp_path: Path, version: int) -> None:
    root = tmp_path / "record"
    _legacy(root, version)
    original = (root / RUN_PATH).read_bytes()
    experiment = load_experiment_record(root)
    before = replay_experiment(root)
    report = build_report(before, experiment_record=experiment, experiment_root=root)
    assert experiment.record_version == version
    assert before.runs[0].task_result.observations[1].value_omitted == (version < 7)
    assert (root / RUN_PATH).read_bytes() == original

    result = CliRunner().invoke(cli, ["records", "compact", str(root)])
    assert result.exit_code == 0, result.output
    assert "Before:" in result.output and "After:" in result.output
    updated = load_experiment_record(root)
    assert updated.record_version == RECORD_VERSION
    assert load_run_record(root / RUN_PATH).record_version == RECORD_VERSION
    after = replay_experiment(root)
    assert before == after
    assert report == build_report(after, experiment_record=updated, experiment_root=root)
    assert report.run_metrics == build_report(after).run_metrics
    assert export_summary_yaml(before) == export_summary_yaml(after)
    assert export_runs_csv(before) == export_runs_csv(after)
    first, second = compact.compact_record(root)
    assert first == second


def test_growing_histories_share_values_and_prefixes(tmp_path: Path) -> None:
    sizes = []
    counts = []
    for turns in (8, 16, 32):
        root = tmp_path / str(turns)
        result = _result(turns)
        record_experiment(result, root, trace_inline_limit_bytes=1)
        sizes.append(sum(p.stat().st_size for p in root.rglob("*") if p.is_file()))
        with closing(sqlite3.connect(root / CONTENT_PATH)) as db:
            rows = db.execute("SELECT sha256, media_type, payload FROM captured_values").fetchall()
        counts.append(len(rows))
        data = b"".join(payload for _, _, payload in rows)
        for digest, media, payload in rows:
            assert sha256(payload).hexdigest() == digest
            assert media == "application/json"
        for prefix in (b"message-", b"tool-", b"reasoning-"):
            assert data.count(prefix) == turns
        for prefix in (b"system-", b"description-", b"schema-"):
            assert data.count(prefix) == 1
        trace = load_yaml(root / "artifacts/a/trace.yaml")["trace"]
        assert len(trace["executions"]) == len(trace["scopes"]) == 1
        assert all(s["execution"] == s["scope"] == 0 for s in trace["signals"])
        events = trace["spans"][0]["events"]
        assert len(events) == turns
        assert all(set(e) == {"signal"} for e in events)
        view = load_yaml(root / RUN_PATH)
        assert (
            view["metrics"]["events"]["request"]["value"]
            == trace["signals"][events[0]["signal"]]["body"]
        )
        assert PROMPT not in (root / RUN_PATH).read_text()
        run = load_run_record(root / RUN_PATH)
        assert run.trace == result.runs[0].trace
        assert run.task_output == result.runs[0].task_result.output
        assert list(run.observations) == result.runs[0].task_result.observations
    assert counts[2] - counts[1] == 2 * (counts[1] - counts[0])
    assert sizes[2] - sizes[1] < 2.6 * (sizes[1] - sizes[0])


def test_blob_integrity_and_escaping(tmp_path: Path) -> None:
    root = tmp_path / "record"
    literal = {"$blob": {"$blob": "1" * 64}}
    with write_values(root) as writer:
        assert writer.value("a" * 253) == "a" * 253
        ref = writer.value("é" * 127)
        assert "$blob" in ref
        escaped = writer.value([literal, [], None])
        empty = writer.value([], force=True)
    with read_values(root) as reader:
        assert reader.value(escaped) == [literal, [], None]
        assert reader.value(empty) == []
        assert reader.value(ref) == "é" * 127
    with closing(sqlite3.connect(root / CONTENT_PATH)) as db, db:
        db.execute("UPDATE captured_values SET payload=? WHERE sha256=?", (b'""', ref["$blob"]))
    with read_values(root) as reader, pytest.raises(RecordingError, match="corrupt"):
        reader.value(ref)
    with pytest.raises(RecordingError, match="requires the experiment"), read_values(None):
        pass
    with pytest.raises(RecordingError, match="Cannot read"), read_values(tmp_path / "missing"):
        pass
    other = tmp_path / "other"
    (other / CONTENT_PATH).parent.mkdir(parents=True)
    (other / CONTENT_PATH).symlink_to(root / CONTENT_PATH)
    with pytest.raises(RecordingError, match="stay inside"), read_values(other):
        pass


def test_interrupted_exchange_preserves_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "record"
    _legacy(root, 7)
    original = replay_experiment(root)

    def interrupt(left: Path, right: Path) -> None:
        assert replay_experiment(right) == original
        raise KeyboardInterrupt

    monkeypatch.setattr(compact, "_exchange", interrupt)
    with pytest.raises(KeyboardInterrupt):
        compact.compact_record(root)
    assert load_experiment_record(root).record_version == 7
    assert replay_experiment(root) == original
    assert not list(tmp_path.glob(".record.finalizing-*"))
    (root / "link").symlink_to(root / RUN_PATH)
    result = CliRunner().invoke(cli, ["records", "compact", str(root)])
    assert result.exit_code == 1 and "symbolic" in result.output


@pytest.mark.parametrize("kind", ["run", "experiment"])
def test_compact_checks_rewritten_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    root = tmp_path / "record"
    _legacy(root, 7)
    original = (root / "experiment.yaml").read_bytes()
    if kind == "run":

        def change_run(path: Path, *, root_dir: Path):
            record = load_run_record(path, root_dir=root_dir)
            return (
                record
                if root_dir == root
                else record.model_copy(update={"task_output": "different"})
            )

        monkeypatch.setattr(compact, "load_run_record", change_run)
    else:

        def change_experiment(path: Path):
            record = load_experiment_record(path)
            return record if path == root else record.model_copy(update={"run_count": 0})

        monkeypatch.setattr(compact, "load_experiment_record", change_experiment)
    with pytest.raises(RecordingError, match=f"changed {kind} evidence"):
        compact.compact_record(root)
    assert (root / "experiment.yaml").read_bytes() == original


def test_invalid_references_fail_closed(tmp_path: Path) -> None:
    root = tmp_path / "record"
    record_experiment(_result(1), root)
    view = load_yaml(root / RUN_PATH)
    with read_values(root) as reader:
        with pytest.raises(RecordingError, match="reference index"):
            transform_trace({"scope": -1}, reader)
        with pytest.raises(RecordingError, match="Expected"):
            reader.value("literal", force=True)
    digest = view["metrics"]["events"]["request"]["value"]["$blob"]
    with closing(sqlite3.connect(root / CONTENT_PATH)) as db, db:
        db.execute("DELETE FROM captured_values WHERE sha256=?", (digest,))
    with pytest.raises(RecordingError, match=digest):
        load_run_record(root / RUN_PATH)


def test_exchange_platform_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    libc = SimpleNamespace(renameat2=lambda *args: -1, renamex_np=lambda *args: -1)
    monkeypatch.setattr(compact.ctypes, "CDLL", lambda *args, **kwargs: libc)
    for platform in ("darwin", "linux", "other"):
        monkeypatch.setattr(compact, "sys", SimpleNamespace(platform=platform))
        with pytest.raises(RecordingError, match="Atomic directory exchange"):
            compact._exchange(tmp_path, tmp_path)


def test_unmatched_span_event_and_direct_view(tmp_path: Path) -> None:
    result = _result(1)
    for run in result.runs:
        assert run.trace
        run.trace = run.trace.model_copy(update={"signals": ()})
    record_experiment(result, tmp_path / "record")
    root = tmp_path / "record"
    view = load_yaml(root / RUN_PATH)
    payload = run_record_payload_from_yaml_view(view, root_dir=root)
    assert "body" in payload["trace"]["spans"][0]["events"][0]
    assert "$blob" in view["trace"]["spans"][0]["events"][0]

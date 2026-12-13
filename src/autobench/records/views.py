from __future__ import annotations as _annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from autobench.data.datasets import case_to_yaml_view
from autobench.data.variants import FactorValue
from autobench.evaluation.scoring import ScoreRecord
from autobench.metrics.observations import Observation
from autobench.metrics.semantics import (
    semantic_registry_payload_from_yaml_view,
    semantic_registry_to_yaml_view,
)
from autobench.protocol.signals import PROTOCOL_VERSION
from autobench.records.artifacts import ArtifactRef
from autobench.records.files import RecordManifest
from autobench.records.models import (
    RECORD_VERSION,
    ExperimentRecord,
    RecordingError,
    RunRecord,
)
from autobench.records.references import transform_run
from autobench.records.storage import EnvironmentMetadata, ResolvedFileHash
from autobench.records.values import ValueWriter, read_values
from autobench.runtime.context import SpanRecord
from autobench.runtime.models import BenchmarkPlan
from autobench.runtime.traces import (
    trace_payload_from_yaml_view,
    trace_to_yaml_view,
)
from autobench.spec import (
    BenchmarkSpec,
    benchmark_spec_payload_from_yaml_view,
    benchmark_spec_to_yaml_view,
)
from autobench.tracking import AssetVersion

# Run records before this version may lack observation values, which writers before Autobench 0.4
# dropped when null or empty; replay marks them `value_omitted` instead of inventing a null.
_OBSERVATION_VALUES_REQUIRED_SINCE = 7


def experiment_summary(record: ExperimentRecord) -> dict[str, Any]:
    return {
        "record": {
            "type": "summary",
            "version": record.record_version,
        },
        "summary": _compact(
            {
                "experiment": record.experiment_id,
                "benchmark": record.benchmark_id,
                "status": record.termination.status.value,
                "partial": record.termination.partial,
                "correlation": (
                    None
                    if record.correlation is None
                    else record.correlation.model_dump(mode="json", exclude_none=True)
                ),
            }
        ),
        "runs": {
            "count": record.run_count,
            "passed": record.passed_count,
            "failed": record.failed_count,
            "errored": record.errored_count,
            "skipped": record.skipped_count,
            "cancelled": record.cancelled_count,
        },
    }


def manifest_to_yaml_view(manifest: RecordManifest) -> dict[str, Any]:
    return {
        "record": {"type": "manifest", "version": manifest.version},
        "experiment": {"id": manifest.experiment_id},
        "files": [
            {
                "path": entry.path,
                "sha256": entry.sha256,
                "bytes": entry.byte_count,
                "kind": entry.kind.value,
                "identity": entry.identity,
            }
            for entry in manifest.files
        ],
    }


def manifest_payload_from_yaml_view(raw: dict[str, Any]) -> dict[str, Any]:
    record = raw.get("record")
    if not isinstance(record, dict) or record.get("type") != "manifest":
        return raw
    experiment = _require_mapping(raw.get("experiment"), "experiment")
    files = raw.get("files", [])
    if not isinstance(files, list):
        raise RecordingError("files must be a list")
    payload_files: list[dict[str, Any]] = []
    for item in files:
        file_entry = _require_mapping(item, "files item")
        payload_files.append(
            {
                "path": file_entry.get("path"),
                "sha256": file_entry.get("sha256"),
                "byte_count": file_entry.get("bytes"),
                "kind": file_entry.get("kind"),
                "identity": file_entry.get("identity"),
            }
        )
    return {
        "version": record.get("version", 1),
        "experiment_id": experiment.get("id"),
        "files": payload_files,
    }


def experiment_record_to_yaml_view(record: ExperimentRecord) -> dict[str, Any]:
    payload = _compact(
        {
            "record": {
                "type": "experiment",
                "version": record.record_version,
                "compacted_from": record.compacted_from,
            },
            "experiment": {
                "id": record.experiment_id,
                "benchmark": record.benchmark_id,
                "correlation": (
                    None
                    if record.correlation is None
                    else record.correlation.model_dump(mode="json", exclude_none=True)
                ),
                "termination": {
                    "status": record.termination.status.value,
                    "partial": record.termination.partial,
                    "post_processing": {
                        "cross_run_derivation": record.termination.cross_run_derivation_complete,
                        "policies": record.termination.policies_complete,
                    },
                    "planned_runs": list(record.termination.planned_run_ids),
                    "recorded_runs": list(record.termination.recorded_run_ids),
                    "missing_runs": list(record.termination.missing_run_ids),
                    "error": (
                        None
                        if record.termination.error is None
                        else record.termination.error.model_dump(mode="json")
                    ),
                },
            },
            "benchmark": {
                "id": record.benchmark_id,
                "dataset": _benchmark_dataset_view(record.plan),
                "cases": list(record.plan.case_ids),
                "counts": {
                    "cases": record.plan.case_count,
                    "variants": record.plan.variant_count,
                    "runs": record.plan.planned_run_count,
                },
                "warnings": list(record.plan.warnings),
                "spec": {
                    "hash": record.spec_hash,
                    "snapshot": _benchmark_spec_snapshot_view(record.spec_snapshot),
                },
            },
            "runs": {
                "count": record.run_count,
                "passed": record.passed_count,
                "failed": record.failed_count,
                "errored": record.errored_count,
                "skipped": record.skipped_count,
                "cancelled": record.cancelled_count,
                "paths": list(record.run_paths),
            },
            "manifest": record.manifest_path,
            "files": _file_hashes_view(record.file_hashes),
            "environment": _environment_yaml_view(record.environment),
            "semantic_registry": semantic_registry_to_yaml_view(record.semantic_registry)[
                "semantic_registry"
            ],
        }
    )
    if record.report_spec_data is not None:
        payload["reports"] = _to_serializable(record.report_spec_data)
    return payload


def experiment_record_payload_from_yaml_view(raw: dict[str, Any]) -> dict[str, Any]:
    record_header = raw.get("record")
    if not isinstance(record_header, dict) or record_header.get("type") != "experiment":
        return raw

    experiment = _require_mapping(raw.get("experiment"), "experiment")
    benchmark = _require_mapping(raw.get("benchmark"), "benchmark")
    runs = _require_mapping(raw.get("runs"), "runs")
    spec = benchmark.get("spec", {})
    if spec is None:
        spec = {}
    if not isinstance(spec, dict):
        raise RecordingError("benchmark.spec must be a mapping")
    raw_environment = raw.get("environment")
    raw_semantic_registry = raw.get("semantic_registry")
    plan = benchmark.get("plan")
    if plan is None:
        plan = _benchmark_plan_payload(benchmark, runs)
    spec_snapshot = _benchmark_spec_snapshot_payload(spec.get("snapshot"))
    termination = experiment.get("termination")
    if termination is None:
        termination = {}
    if not isinstance(termination, dict):
        raise RecordingError("experiment.termination must be a mapping")
    post_processing = termination.get("post_processing", {})
    if post_processing is None:
        post_processing = {}
    if not isinstance(post_processing, dict):
        raise RecordingError("experiment.termination.post_processing must be a mapping")

    payload = _compact(
        {
            "record_version": record_header.get("version", RECORD_VERSION),
            "compacted_from": record_header.get("compacted_from"),
            "experiment_id": experiment.get("id"),
            "benchmark_id": benchmark.get("id", experiment.get("benchmark")),
            "plan": plan,
            "environment": _environment_payload(raw_environment),
            "termination": {
                "status": termination.get("status", "completed"),
                "partial": termination.get("partial", False),
                "cross_run_derivation_complete": post_processing.get("cross_run_derivation", True),
                "policies_complete": post_processing.get("policies", True),
                "planned_run_ids": termination.get("planned_runs", []),
                "recorded_run_ids": termination.get("recorded_runs", []),
                "missing_run_ids": termination.get("missing_runs", []),
                "error": termination.get("error"),
            },
            "semantic_registry": (
                semantic_registry_payload_from_yaml_view(raw_semantic_registry)
                if raw_semantic_registry is not None
                else None
            ),
            "spec_snapshot": spec_snapshot,
            "spec_hash": spec.get("hash"),
            "file_hashes": _file_hashes_payload(raw.get("files")),
            "manifest_path": raw.get("manifest"),
            "run_paths": runs.get("paths", []),
            "run_count": runs.get("count"),
            "passed_count": runs.get("passed", 0),
            "failed_count": runs.get("failed", 0),
            "errored_count": runs.get("errored", 0),
            "skipped_count": runs.get("skipped", 0),
            "cancelled_count": runs.get("cancelled", 0),
            "correlation": experiment.get("correlation"),
        }
    )
    if spec_snapshot is not None:
        payload["spec_snapshot"] = spec_snapshot
    if "reports" in raw:
        payload["report_spec_data"] = raw["reports"]
    return payload


def run_record_to_yaml_view(
    record: RunRecord, *, values: ValueWriter | None = None
) -> dict[str, Any]:
    output = _to_serializable(record.task_output)
    payload = {
        "record": {
            "type": "run",
            "version": record.record_version,
            "compacted_from": record.compacted_from,
        },
        "protocol": _compact(
            {
                "name": "abp" if record.protocol_version is not None else None,
                "version": record.protocol_version,
                "semantic_registry": record.semantic_registry_version,
            }
        ),
        "run": _compact(
            {
                "id": record.run_id,
                "parent": record.parent_run_id,
                "experiment": record.experiment_id,
                "benchmark": record.benchmark_id,
                "case": record.case_id,
                "variant": record.variant_id,
                "status": record.status.value,
                "partial": record.partial,
                "end_reason": record.end_reason.value,
                "correlation": (
                    None
                    if record.correlation is None
                    else record.correlation.model_dump(mode="json", exclude_none=True)
                ),
                "outcome": {
                    "evaluation": record.evaluation_status.value,
                    "task": record.task_status.value,
                },
            }
        ),
        "case": case_to_yaml_view(record.case),
        "variant": _variant_view(record),
        "scores": _scores_view(record.scores),
        "metrics": _observations_view(record.observations),
        "trace": _trace_view(record),
        "spans": _spans_view(record.spans),
        "artifacts": _artifacts_view(record.artifacts),
        "assets": _asset_versions_view(record.asset_versions),
        "asset_uses": [use.model_dump(mode="json") for use in record.asset_uses],
        "errors": _errors_view(record),
        "canonicalization": _compact(
            {
                "source_snapshots": [
                    snapshot.model_dump(mode="json") for snapshot in record.source_snapshots
                ],
                "results": [result.model_dump(mode="json") for result in record.canonicalizations],
            }
        ),
        "extraction": _compact(
            {
                "results": [result.model_dump(mode="json") for result in record.extractions],
            }
        ),
        "lineage": None if record.lineage is None else record.lineage.model_dump(mode="json"),
        "extensions": _to_serializable(record.extensions),
    }
    # Keep captured trace bodies intact, including nulls and empty containers.
    trace = payload.pop("trace")
    compacted = _compact(payload)
    if trace:
        compacted["trace"] = trace
    if record.task_output is not None:
        compacted["output"] = output
    # Factor values are configuration, including nulls and empty containers.
    compacted["variant"] = _variant_view(record)
    if values is not None:
        compacted["record"]["encoding"] = "sha256"
        transform_run(compacted, values)
    return compacted


def _benchmark_dataset_view(plan: BenchmarkPlan) -> dict[str, Any]:
    return _compact(
        {
            "id": plan.dataset_id,
            "version": plan.dataset_version,
            "hash": plan.dataset_hash,
        }
    )


def _benchmark_spec_snapshot_view(snapshot: dict[str, Any] | None) -> Any:
    if snapshot is None:
        return None
    try:
        normalized_snapshot = benchmark_spec_payload_from_yaml_view(snapshot)
        return benchmark_spec_to_yaml_view(BenchmarkSpec.model_validate(normalized_snapshot))
    except Exception:
        return _to_serializable(snapshot)


def _benchmark_spec_snapshot_payload(snapshot: Any) -> Any:
    if snapshot is None:
        return None
    if not isinstance(snapshot, dict):
        return snapshot
    try:
        return benchmark_spec_payload_from_yaml_view(snapshot)
    except Exception:
        return snapshot


def _benchmark_plan_payload(
    raw_benchmark: dict[str, Any],
    raw_runs: dict[str, Any],
) -> dict[str, Any]:
    raw_dataset = raw_benchmark.get("dataset")
    dataset = _require_mapping(raw_dataset, "benchmark.dataset") if raw_dataset is not None else {}
    raw_counts = raw_benchmark.get("counts")
    counts = _require_mapping(raw_counts, "benchmark.counts") if raw_counts is not None else {}
    raw_cases = raw_benchmark.get("cases", [])
    if raw_cases is None:
        raw_cases = []
    if not isinstance(raw_cases, list):
        raise RecordingError("benchmark.cases must be a list")
    raw_warnings = raw_benchmark.get("warnings", [])
    if raw_warnings is None:
        raw_warnings = []
    if not isinstance(raw_warnings, list):
        raise RecordingError("benchmark.warnings must be a list")
    return _compact(
        {
            "benchmark_id": raw_benchmark.get("id"),
            "dataset_id": dataset.get("id"),
            "dataset_version": dataset.get("version"),
            "dataset_hash": dataset.get("hash"),
            "case_ids": raw_cases,
            "case_count": counts.get("cases", len(raw_cases)),
            "variant_count": counts.get("variants"),
            "planned_run_count": counts.get("runs", raw_runs.get("count")),
            "warnings": raw_warnings,
        }
    )


def _environment_yaml_view(environment: EnvironmentMetadata) -> dict[str, Any]:
    return {
        "python": environment.python_version,
        "platform": environment.platform,
        "cwd": environment.cwd,
    }


def _environment_payload(raw_environment: Any) -> dict[str, Any] | None:
    if raw_environment is None:
        return None
    environment = _require_mapping(raw_environment, "environment")
    return _compact(
        {
            "python_version": environment.get("python", environment.get("python_version")),
            "platform": environment.get("platform"),
            "cwd": environment.get("cwd"),
        }
    )


def _file_hashes_view(file_hashes: tuple[ResolvedFileHash, ...]) -> dict[str, str]:
    return {file_hash.path: file_hash.sha256 for file_hash in file_hashes}


def _file_hashes_payload(raw_files: Any) -> list[dict[str, Any]]:
    if raw_files is None:
        return []
    if isinstance(raw_files, list):
        return [dict(file_hash) for file_hash in raw_files if isinstance(file_hash, dict)]
    if not isinstance(raw_files, dict):
        raise RecordingError("files must be a mapping or list")
    return [
        {"path": path, "sha256": sha256}
        for path, sha256 in raw_files.items()
        if isinstance(path, str) and isinstance(sha256, str)
    ]


def run_record_payload_from_yaml_view(
    raw: dict[str, Any], *, root_dir: Path | None = None
) -> dict[str, Any]:
    record_header = raw.get("record")
    if not isinstance(record_header, dict) or record_header.get("type") != "run":
        return raw

    if record_header.get("version") == 8 and record_header.get("encoding") == "sha256":
        raw = deepcopy(raw)
        with read_values(root_dir) as values:
            transform_run(raw, values)
    run = _require_mapping(raw.get("run"), "run")
    outcome = run.get("outcome", {})
    if outcome is None:
        outcome = {}
    if not isinstance(outcome, dict):
        raise RecordingError("run.outcome must be a mapping")

    protocol = raw.get("protocol", {})
    if protocol is None:
        protocol = {}
    if not isinstance(protocol, dict):
        raise RecordingError("protocol must be a mapping")
    if protocol.get("name") not in (None, "abp"):
        raise RecordingError("protocol.name must be 'abp'")
    trace, trace_artifact, trace_extensions = _trace_payload(raw.get("trace"), protocol)
    canonicalization = raw.get("canonicalization", {})
    if canonicalization is None:
        canonicalization = {}
    if not isinstance(canonicalization, dict):
        raise RecordingError("canonicalization must be a mapping")
    extraction = raw.get("extraction", {})
    if extraction is None:
        extraction = {}
    if not isinstance(extraction, dict):
        raise RecordingError("extraction must be a mapping")

    record_version = record_header.get("version", RECORD_VERSION)
    payload: dict[str, Any] = {
        "record_version": record_version,
        "compacted_from": record_header.get("compacted_from"),
        "protocol_version": protocol.get("version"),
        "semantic_registry_version": protocol.get("semantic_registry"),
        "run_id": run.get("id"),
        "experiment_id": run.get("experiment"),
        "benchmark_id": run.get("benchmark"),
        "case_id": run.get("case"),
        "variant_id": run.get("variant"),
        "correlation": run.get("correlation"),
        "status": run.get("status"),
        "partial": run.get("partial", False),
        "end_reason": run.get("end_reason"),
        "evaluation_status": outcome.get("evaluation", run.get("status")),
        "task_status": outcome.get("task", run.get("status")),
        "case": raw.get("case", {"id": run.get("case")}),
        "task_output": raw.get("output"),
        "scores": _scores_payload(raw.get("scores")),
        "observations": _observations_payload(raw.get("metrics"), record_version=record_version),
        "spans": _spans_payload(raw.get("spans")),
        "trace": trace,
        "trace_artifact": trace_artifact,
        "trace_extensions": trace_extensions,
        "artifacts": _artifacts_payload(raw.get("artifacts")),
        "factors": _factors_payload(raw.get("variant")),
        "asset_versions": _asset_versions_payload(raw.get("assets")),
        "asset_uses": raw.get("asset_uses", []),
        "parent_run_id": run.get("parent"),
        "lineage": raw.get("lineage"),
        "source_snapshots": canonicalization.get("source_snapshots", []),
        "canonicalizations": canonicalization.get("results", []),
        "extractions": extraction.get("results", []),
        "extensions": _record_extensions(raw),
    }
    errors = _errors_payload(raw.get("errors"))
    if errors:
        payload["errors"] = errors
        payload["error"] = errors[0]
    elif raw.get("error") is not None:
        payload["error"] = raw["error"]
        payload["errors"] = [raw["error"]]
    compacted = _compact(payload)
    compacted["factors"] = payload["factors"]
    if record_version == 8:
        for key in ("trace", "task_output"):
            if payload[key] is not None:
                compacted[key] = payload[key]
    return compacted


def _variant_view(record: RunRecord) -> dict[str, Any]:
    view: dict[str, Any] = {"id": record.variant_id}
    if record.factors:
        view["factors"] = _factor_mapping(record.factors)
    return view


def _factor_mapping(factors: tuple[FactorValue, ...]) -> dict[str, Any]:
    """Factors by name; a mapping value is always nested under ``value`` to stay unambiguous."""
    mapped: dict[str, Any] = {}
    for factor in factors:
        value = _to_serializable(factor.value)
        if factor.semantic_type is None and not factor.optimize and not isinstance(value, dict):
            mapped[factor.name] = value
            continue
        entry: dict[str, Any] = {"value": value}
        if factor.semantic_type is not None:
            entry["semantic"] = factor.semantic_type
        if factor.optimize:
            entry["optimize"] = True
        mapped[factor.name] = entry
    return mapped


def _scores_view(scores: tuple[ScoreRecord, ...]) -> dict[str, Any]:
    mapped: dict[str, Any] = {}
    for score in scores:
        mapped[_unique_key(mapped, score.name)] = _compact(
            {
                "value": _to_serializable(score.value),
                "passed": score.value if isinstance(score.value, bool) else None,
                "semantic": score.semantic_type,
                "unit": score.unit,
                "goal": score.direction.value if score.direction is not None else None,
                "role": score.role.value if score.role is not None else None,
                "optional": score.optional or None,
                "actual": _to_serializable(score.actual_value),
                "expected": _to_serializable(score.expected_value),
                "span": score.span_id,
                "error": _model_dump(score.error) if score.error is not None else None,
                "tags": _to_serializable(score.tags),
            }
        )
    return mapped


def _observations_view(observations: tuple[Observation, ...]) -> dict[str, Any]:
    groups: dict[str, dict[str, Any]] = {
        "factors": {},
        "measurements": {},
        "diagnostics": {},
        "events": {},
    }
    for sequence, observation in enumerate(observations, start=1):
        group = _observation_group(observation)
        groups[group][_unique_key(groups[group], observation.name)] = _compact(
            {
                "sequence": sequence,
                "id": observation.id,
                "name": observation.name,
                "kind": observation.kind.value,
                **(
                    {"value_omitted": True}
                    if observation.value_omitted
                    else {"value": _to_serializable(observation.value)}
                ),
                "semantic": observation.semantic_type,
                "unit": observation.unit,
                "goal": observation.direction.value if observation.direction is not None else None,
                "role": observation.role.value if observation.role is not None else None,
                "span": observation.span_id,
                "source": str(observation.source) if observation.source is not None else None,
                "tags": _to_serializable(observation.tags),
                "case": observation.case_id,
                "variant": observation.variant_id,
            }
        )
    return {group: entries for group, entries in groups.items() if entries}


def _observation_group(observation: Observation) -> str:
    if observation.kind.value == "factor":
        return "factors"
    if observation.kind.value == "metric":
        if observation.role is not None and observation.role.value == "diagnostic":
            return "diagnostics"
        return "measurements"
    return "events"


def _spans_view(spans: tuple[SpanRecord, ...]) -> dict[str, Any]:
    mapped: dict[str, Any] = {}
    for span in spans:
        mapped[span.id] = _compact(
            {
                "name": span.name,
                "kind": str(span.kind),
                "parent": span.parent_id,
                "started_at": span.started_at.isoformat(),
                "ended_at": None if span.ended_at is None else span.ended_at.isoformat(),
                "duration": span.duration_seconds,
                "input": _to_serializable(span.input),
                "output": _to_serializable(span.output),
                "attributes": _to_serializable(span.attributes),
                "usage": _to_serializable(span.usage),
                "observations": span.observations,
                "artifacts": span.artifacts,
                "error": _model_dump(span.error) if span.error is not None else None,
                "tags": _to_serializable(span.tags),
            }
        )
    return mapped


def _trace_view(record: RunRecord) -> dict[str, Any]:
    if record.trace_artifact is not None:
        tags = record.trace_artifact.tags
        return _compact(
            {
                "id": tags.get("trace_id"),
                "partial": tags.get("partial"),
                "spans": tags.get("span_count"),
                "signals": tags.get("signal_count"),
                "artifact": {
                    "id": record.trace_artifact.id,
                    "name": record.trace_artifact.name,
                    "media": record.trace_artifact.media_type,
                    "path": record.trace_artifact.value,
                },
                "extensions": _to_serializable(record.trace_extensions),
            }
        )
    if record.trace is None:
        return {}
    return trace_to_yaml_view(record.trace, extensions=record.trace_extensions)["trace"]


def _trace_payload(
    raw_trace: Any,
    protocol: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any]]:
    if raw_trace is None:
        return None, None, {}
    trace = _require_mapping(raw_trace, "trace")
    raw_artifact = trace.get("artifact")
    if raw_artifact is not None:
        artifact = _require_mapping(raw_artifact, "trace.artifact")
        extensions = trace.get("extensions", {})
        if not isinstance(extensions, dict):
            raise RecordingError("trace.extensions must be a mapping")
        return (
            None,
            _compact(
                {
                    "id": artifact.get("id", "abp_trace"),
                    "name": artifact.get("name", "ABP trace"),
                    "media_type": artifact.get("media", artifact.get("media_type")),
                    "value": artifact.get("path", artifact.get("value")),
                    "tags": {
                        "trace_id": trace.get("id"),
                        "partial": trace.get("partial", False),
                        "span_count": trace.get("spans", 0),
                        "signal_count": trace.get("signals", 0),
                    },
                }
            ),
            dict(extensions),
        )
    payload, extensions = trace_payload_from_yaml_view(trace)
    payload.setdefault("protocol", protocol.get("name", "abp"))
    payload.setdefault("protocol_version", protocol.get("version", PROTOCOL_VERSION))
    return payload, None, extensions


def _record_extensions(raw: dict[str, Any]) -> dict[str, Any]:
    extensions = raw.get("extensions", {})
    if not isinstance(extensions, dict):
        raise RecordingError("extensions must be a mapping")
    known = {
        "record",
        "protocol",
        "run",
        "case",
        "variant",
        "scores",
        "metrics",
        "trace",
        "spans",
        "artifacts",
        "assets",
        "asset_uses",
        "errors",
        "error",
        "canonicalization",
        "extraction",
        "lineage",
        "extensions",
        "output",
    }
    preserved = dict(extensions)
    preserved.update({key: value for key, value in raw.items() if key not in known})
    return preserved


def _artifacts_view(artifacts: tuple[ArtifactRef, ...]) -> dict[str, Any]:
    mapped: dict[str, Any] = {}
    for artifact in artifacts:
        mapped[_unique_key(mapped, artifact.name)] = _compact(
            {
                "id": artifact.id,
                "name": artifact.name,
                "media": artifact.media_type,
                "path": artifact.value if isinstance(artifact.value, str) else None,
                "value": None
                if isinstance(artifact.value, str)
                else _to_serializable(artifact.value),
                "span": artifact.span_id,
                "tags": _to_serializable(artifact.tags),
                "source": artifact.source.value,
                "state": artifact.state.value,
                "sha256": artifact.sha256,
                "byte_count": artifact.byte_count,
                "filename": artifact.filename,
                "symlink_followed": artifact.symlink_followed or None,
            }
        )
    return mapped


def _asset_versions_view(asset_versions: tuple[AssetVersion, ...]) -> dict[str, Any]:
    mapped: dict[str, Any] = {}
    for asset_version in asset_versions:
        mapped[_unique_key(mapped, asset_version.asset_id)] = _compact(
            {
                "asset_id": asset_version.asset_id,
                "version": asset_version.version,
                "content_hash": asset_version.content_hash,
                "source_hash": asset_version.source_hash,
                "source_path": asset_version.source_path,
                "git_commit": asset_version.git_commit,
                "parent": asset_version.parent_version,
                "metadata": _to_serializable(asset_version.metadata),
            }
        )
    return mapped


def _errors_view(record: RunRecord) -> dict[str, Any]:
    if record.error is None and not record.errors:
        return {}
    all_errors = [_model_dump(error) for error in record.errors]
    return _compact(
        {
            "primary": _model_dump(record.error) if record.error is not None else None,
            "all": all_errors,
        }
    )


def _scores_payload(raw_scores: Any) -> list[dict[str, Any]]:
    if raw_scores is None:
        return []
    if isinstance(raw_scores, list):
        return [dict(score) for score in raw_scores if isinstance(score, dict)]
    if not isinstance(raw_scores, dict):
        raise RecordingError("scores must be a mapping or list")
    scores: list[dict[str, Any]] = []
    for name, raw_score in raw_scores.items():
        score = _require_mapping(raw_score, f"scores.{name}")
        scores.append(
            _compact(
                {
                    "name": score.get("name", name),
                    "semantic_type": score.get("semantic", score.get("semantic_type")),
                    "value": score.get("value"),
                    "unit": score.get("unit"),
                    "direction": score.get("goal", score.get("direction")),
                    "role": score.get("role"),
                    "optional": score.get("optional", False),
                    "actual_value": score.get("actual", score.get("actual_value")),
                    "expected_value": score.get("expected", score.get("expected_value")),
                    "span_id": score.get("span", score.get("span_id")),
                    "error": score.get("error"),
                    "tags": score.get("tags", {}),
                }
            )
        )
    return scores


def _observations_payload(raw_metrics: Any, *, record_version: Any) -> list[dict[str, Any]]:
    if raw_metrics is None:
        return []
    if isinstance(raw_metrics, list):
        return [dict(metric) for metric in raw_metrics if isinstance(metric, dict)]
    if not isinstance(raw_metrics, dict):
        raise RecordingError("metrics must be a mapping or list")

    values_required = (
        not isinstance(record_version, int) or record_version >= _OBSERVATION_VALUES_REQUIRED_SINCE
    )
    observations: list[tuple[int, bool, dict[str, Any]]] = []
    for group, default_kind in (
        ("factors", "factor"),
        ("measurements", "metric"),
        ("diagnostics", "metric"),
        ("events", "event"),
    ):
        raw_group = raw_metrics.get(group)
        if raw_group is None:
            continue
        if not isinstance(raw_group, dict):
            raise RecordingError(f"metrics.{group} must be a mapping")
        for name, raw_observation in raw_group.items():
            observation = _require_mapping(raw_observation, f"metrics.{group}.{name}")
            value_omitted = observation.get("value_omitted", False)
            if "value" not in observation and not value_omitted:
                if values_required:
                    raise RecordingError(f"metrics.{group}.{name}.value is required")
                value_omitted = True
            sequence = observation.get("sequence")
            if sequence is not None and (
                not isinstance(sequence, int) or isinstance(sequence, bool)
            ):
                raise RecordingError(f"metrics.{group}.{name}.sequence must be an integer")
            observations.append(
                (
                    0 if sequence is None else sequence,
                    sequence is not None,
                    _compact(
                        {
                            "id": observation.get("id", name),
                            "name": observation.get("name", name),
                            "kind": observation.get("kind", default_kind),
                            "semantic_type": observation.get(
                                "semantic", observation.get("semantic_type")
                            ),
                            "value": observation.get("value"),
                            "value_omitted": value_omitted,
                            "unit": observation.get("unit"),
                            "direction": observation.get("goal", observation.get("direction")),
                            "role": observation.get("role"),
                            "span_id": observation.get("span", observation.get("span_id")),
                            "source": observation.get("source"),
                            "tags": observation.get("tags", {}),
                            "case_id": observation.get("case", observation.get("case_id")),
                            "variant_id": observation.get("variant", observation.get("variant_id")),
                        }
                    ),
                )
            )
    if all(has_sequence for _, has_sequence, _ in observations):
        observations.sort(key=lambda item: item[0])
    return [observation for _, _, observation in observations]


def _spans_payload(raw_spans: Any) -> list[dict[str, Any]]:
    if raw_spans is None:
        return []
    if isinstance(raw_spans, list):
        return [dict(span) for span in raw_spans if isinstance(span, dict)]
    if not isinstance(raw_spans, dict):
        raise RecordingError("spans must be a mapping or list")
    spans: list[dict[str, Any]] = []
    for span_id, raw_span in raw_spans.items():
        span = _require_mapping(raw_span, f"spans.{span_id}")
        spans.append(
            _compact(
                {
                    "id": span.get("id", span_id),
                    "name": span.get("name", span_id),
                    "kind": span.get("kind", "custom"),
                    "parent_id": span.get("parent", span.get("parent_id")),
                    "started_at": span.get("started_at"),
                    "ended_at": span.get("ended_at"),
                    "duration_seconds": span.get("duration", span.get("duration_seconds")),
                    "input": span.get("input"),
                    "output": span.get("output"),
                    "attributes": span.get("attributes", {}),
                    "usage": span.get("usage", {}),
                    "observations": span.get("observations", []),
                    "artifacts": span.get("artifacts", []),
                    "error": span.get("error"),
                    "tags": span.get("tags", {}),
                }
            )
        )
    return spans


def _artifacts_payload(raw_artifacts: Any) -> list[dict[str, Any]]:
    if raw_artifacts is None:
        return []
    if isinstance(raw_artifacts, list):
        return [dict(artifact) for artifact in raw_artifacts if isinstance(artifact, dict)]
    if not isinstance(raw_artifacts, dict):
        raise RecordingError("artifacts must be a mapping or list")
    artifacts: list[dict[str, Any]] = []
    for name, raw_artifact in raw_artifacts.items():
        artifact = _require_mapping(raw_artifact, f"artifacts.{name}")
        artifacts.append(
            _compact(
                {
                    "id": artifact.get("id", name),
                    "name": artifact.get("name", name),
                    "media_type": artifact.get("media", artifact.get("media_type")),
                    "value": artifact.get("path", artifact.get("value")),
                    "span_id": artifact.get("span", artifact.get("span_id")),
                    "tags": artifact.get("tags", {}),
                    "source": artifact.get("source", "value"),
                    "state": artifact.get("state", "complete"),
                    "sha256": artifact.get("sha256"),
                    "byte_count": artifact.get("byte_count"),
                    "filename": artifact.get("filename"),
                    "symlink_followed": artifact.get("symlink_followed", False),
                }
            )
        )
    return artifacts


_FACTOR_FIELDS = frozenset({"value", "semantic", "semantic_type", "optimize"})


def _factors_payload(raw_variant: Any) -> list[dict[str, Any]]:
    if raw_variant is None:
        return []
    variant = _require_mapping(raw_variant, "variant")
    raw_factors = variant.get("factors", {})
    if isinstance(raw_factors, list):
        return [dict(factor) for factor in raw_factors if isinstance(factor, dict)]
    if not isinstance(raw_factors, dict):
        raise RecordingError("variant.factors must be a mapping or list")
    factors: list[dict[str, Any]] = []
    for name, raw_factor in raw_factors.items():
        # Records before Autobench 0.6 wrote a plain mapping value without nesting it.
        if isinstance(raw_factor, dict) and _FACTOR_FIELDS & raw_factor.keys():
            factors.append(
                {
                    "name": name,
                    "value": raw_factor.get("value"),
                    "semantic_type": raw_factor.get("semantic", raw_factor.get("semantic_type")),
                    "optimize": raw_factor.get("optimize", False),
                }
            )
        else:
            factors.append({"name": name, "value": raw_factor})
    return factors


def _asset_versions_payload(raw_assets: Any) -> list[dict[str, Any]]:
    if raw_assets is None:
        return []
    if isinstance(raw_assets, list):
        return [dict(asset) for asset in raw_assets if isinstance(asset, dict)]
    if not isinstance(raw_assets, dict):
        raise RecordingError("assets must be a mapping or list")
    versions: list[dict[str, Any]] = []
    for asset_id, raw_asset in raw_assets.items():
        asset = _require_mapping(raw_asset, f"assets.{asset_id}")
        versions.append(
            _compact(
                {
                    "asset_id": asset.get("asset_id", asset_id),
                    "version": asset.get("version"),
                    "content_hash": asset.get("content_hash"),
                    "source_hash": asset.get("source_hash"),
                    "source_path": asset.get("source_path"),
                    "git_commit": asset.get("git_commit"),
                    "parent_version": asset.get("parent", asset.get("parent_version")),
                    "metadata": asset.get("metadata", {}),
                }
            )
        )
    return versions


def _errors_payload(raw_errors: Any) -> list[dict[str, Any]]:
    if raw_errors is None:
        return []
    if isinstance(raw_errors, list):
        return [dict(error) for error in raw_errors if isinstance(error, dict)]
    if not isinstance(raw_errors, dict):
        raise RecordingError("errors must be a mapping or list")
    raw_all = raw_errors.get("all")
    if isinstance(raw_all, list):
        return [dict(error) for error in raw_all if isinstance(error, dict)]
    primary = raw_errors.get("primary")
    if isinstance(primary, dict):
        return [dict(primary)]
    return []


def _require_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RecordingError(f"{label} must be a mapping")
    return dict(value)


def _unique_key(mapped: dict[str, Any], key: str) -> str:
    candidate = key
    index = 2
    while candidate in mapped:
        candidate = f"{key}_{index}"
        index += 1
    return candidate


def _compact(value: Any) -> Any:
    if isinstance(value, dict):
        compacted = {
            key: compacted
            for key, item in value.items()
            if (compacted := _compact(item)) not in (None, {}, [], ())
        }
        # Observation values are evidence, including nested nulls and empty containers.
        if {"id", "name", "kind", "value"} <= value.keys():
            compacted["value"] = value["value"]
        return compacted
    if isinstance(value, list):
        return [compacted for item in value if (compacted := _compact(item)) is not None]
    return value


def _model_dump(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(mode="json")


def _to_serializable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(
            mode="json",
            fallback=lambda item: f"<{type(item).__qualname__}>",
        )
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple | list):
        return [_to_serializable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _to_serializable(item) for key, item in value.items()}
    if value is None or isinstance(value, str | int | float | bool):
        return value
    return repr(value)


__all__ = (
    "experiment_record_payload_from_yaml_view",
    "experiment_record_to_yaml_view",
    "experiment_summary",
    "manifest_payload_from_yaml_view",
    "manifest_to_yaml_view",
    "run_record_payload_from_yaml_view",
    "run_record_to_yaml_view",
)

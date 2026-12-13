"""Translate between self-contained evidence views and the published wire format."""

from __future__ import annotations

from typing import Any

from autobench.records.models import RecordingError
from autobench.records.values import ValueReader, ValueWriter

Values = ValueReader | ValueWriter
Mapping = dict[str, Any]
_SIGNAL_GROUPS = ("events", "measurements", "links", "references")


def _fields(values: Values, obj: Mapping, *keys: str) -> None:
    for key in keys:
        if key in obj:
            obj[key] = values.value(obj[key])


def transform_run(run: Mapping, values: Values) -> None:
    """Transform only evidence slots, never user-defined metric or span names."""
    _fields(values, run, "output", "extensions", "canonicalization", "extraction")
    _fields(values, run.get("case", {}), "input", "expected", "metadata", "tags")
    factors = run.get("variant", {}).get("factors", {})
    _fields(values, factors, *factors)
    for score in run.get("scores", {}).values():
        _fields(values, score, "value", "actual", "expected", "tags")
    for group, observations in run.get("metrics", {}).items():
        for observation in observations.values():
            if "value" in observation:
                observation["value"] = values.value(observation["value"], force=group == "events")
            _fields(values, observation, "tags")
    for span in run.get("spans", {}).values():
        _fields(values, span, "input", "output", "attributes", "usage", "tags")
    for asset in run.get("assets", {}).values():
        _fields(values, asset, "metadata")
    trace = run.get("trace")
    if trace is not None and "artifact" not in trace:
        transform_trace(trace, values)


def _lookup(entries: list[Mapping], index: int) -> Mapping:
    if type(index) is not int or not 0 <= index < len(entries):
        raise RecordingError(f"Invalid trace reference index: {index}")
    return entries[index]


def transform_trace(trace: Mapping, values: Values) -> None:
    signals = trace.get("signals", [])
    spans = trace.get("spans", [])
    # Compare the entire signal before using its index. Partial/imported
    # traces can contain events absent from signals, or even duplicate ids.
    if isinstance(values, ValueWriter):
        positions = {s["signal_id"]: i for i, s in enumerate(signals)}
        for owner in [trace, *spans]:
            for group in _SIGNAL_GROUPS:
                for i, signal in enumerate(owner.get(group, [])):
                    index = positions.get(signal["signal_id"])
                    if index is not None and signal == signals[index]:
                        owner[group][i] = {"signal": index}
                    else:
                        owner[group][i] = values.value(signal, force=True)

    for field, table in (("execution", "executions"), ("scope", "scopes")):
        entries: list[Mapping] = trace.pop(table, [])
        for obj in [trace, *spans, *signals]:
            entry = obj.get(field)
            if entry is None:
                continue
            if isinstance(values, ValueWriter):
                if entry not in entries:
                    entries.append(entry)
                obj[field] = entries.index(entry)
            else:
                obj[field] = _lookup(entries, entry)
        if isinstance(values, ValueWriter) and entries:
            trace[table] = entries

    _fields(values, trace, "extensions", "diagnostics")
    for obj in [*spans, *signals]:
        _fields(values, obj, "attributes", "source_attributes", "output", "usage", "stream")
        if "body" in obj:
            obj["body"] = values.value(obj["body"], force=True)

    if isinstance(values, ValueReader):
        for owner in [trace, *spans]:
            for group in _SIGNAL_GROUPS:
                for i, ref in enumerate(owner.get(group, [])):
                    owner[group][i] = (
                        _lookup(signals, ref["signal"])
                        if "signal" in ref
                        else values.value(ref, force=True)
                    )

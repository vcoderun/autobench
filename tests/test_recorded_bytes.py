"""A run whose values have no JSON form (bytes that are not UTF-8, an object of any class) is
staged, published and replayed."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent
from typing import Any

import pytest
from pydantic import BaseModel

from autobench import (
    BenchmarkInfo,
    BenchmarkSpec,
    Case,
    DatasetSpec,
    FileRecorder,
    PartialRunSnapshot,
    RunPhase,
    TaskResult,
    TaskSpec,
    Variant,
    replay_experiment,
    run_benchmark_spec,
)
from autobench.records.staging import partial_snapshot_hash
from autobench.runtime.tasks import TaskStatus
from autobench.values import without_raw_bytes

PNG = b"\x89PNG\r\n\x1a\n"


class Holder(BaseModel):
    image: bytes


@dataclass
class Frame:
    pixels: bytes


class Picture:
    def __repr__(self) -> str:
        return "<picture 40x30>"


class Album(BaseModel):
    title: str
    cover: Any = None


def test_bytes_that_are_not_utf8_are_written_as_their_repr() -> None:
    assert without_raw_bytes(PNG) == repr(PNG)
    assert without_raw_bytes(bytearray(PNG)) == repr(PNG)
    assert without_raw_bytes(memoryview(PNG)) == repr(PNG)
    # Bytes that are text stay bytes: they are written as that text, as before.
    assert without_raw_bytes(b"plain") == b"plain"
    assert without_raw_bytes(
        {"image": PNG, "rows": [(PNG, 1), {PNG}], "model": Holder(image=PNG), "frame": Frame(PNG)}
    ) == {
        "image": repr(PNG),
        "rows": [[repr(PNG), 1], [repr(PNG)]],
        "model": {"image": repr(PNG)},
        "frame": {"pixels": repr(PNG)},
    }
    assert without_raw_bytes({"count": 3, "name": "yard"}) == {"count": 3, "name": "yard"}


def test_a_recorded_value_keeps_its_json_form_unless_it_cannot_be_written() -> None:
    text = TaskResult(status=TaskStatus.PASSED, output={"note": b"plain", "count": 3})
    raw = TaskResult(status=TaskStatus.PASSED, output={"image": PNG, "note": b"plain"})

    assert text.model_dump(mode="json")["output"] == {"note": "plain", "count": 3}
    assert raw.model_dump(mode="json")["output"] == {"image": repr(PNG), "note": "plain"}
    # Only the JSON form changes: the value itself is kept as it came.
    assert raw.model_dump()["output"] == {"image": PNG, "note": b"plain"}


def test_an_object_of_any_class_is_written_as_its_repr() -> None:
    output = {"found": Picture(), "raw": PNG, "album": Album(title="May", cover=Picture()), "n": 3}
    result = TaskResult(status=TaskStatus.PASSED, output=output)

    assert result.model_dump(mode="json")["output"] == {
        "found": "<picture 40x30>",
        "raw": repr(PNG),
        "album": {"title": "May", "cover": "<picture 40x30>"},
        "n": 3,
    }
    assert result.model_dump()["output"]["found"] is output["found"]


def test_a_checkpoint_of_a_run_holding_raw_bytes_can_be_hashed() -> None:
    snapshot = PartialRunSnapshot(
        run_id="run_1",
        experiment_id="exp_1",
        benchmark_id="bench",
        case_id="case_1",
        variant_id="variant_1",
        name="checkpoint",
        phase=RunPhase.EXECUTING,
        task_output={"image": PNG},
    )

    assert len(partial_snapshot_hash(snapshot)) == 64


@pytest.mark.parametrize(
    ("case_id", "made"),
    [("raw_bytes", 'b"\\x89PNG\\r\\n\\x1a\\n"'), ("raw_object", "object()")],
)
async def test_a_run_holding_such_a_value_is_published_with_the_other_runs(
    case_id: str, made: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / f"{case_id}_task.py").write_text(
        dedent(
            """
            IMAGE = MADE


            def run(ctx, case):
                if not case.id.startswith("raw"):
                    return {"text": "plain"}
                with ctx.span("render", input={"image": IMAGE}, attributes={"head": IMAGE}) as span:
                    span.set_output(IMAGE)
                return {"image": IMAGE}
            """
        )
        .strip()
        .replace("MADE", made)
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    spec = BenchmarkSpec(
        benchmark=BenchmarkInfo(id="value_task"),
        dataset=DatasetSpec(
            cases=[Case(id="plain_first"), Case(id=case_id), Case(id="plain_last")]
        ),
        task=TaskSpec(kind="python", target=f"{case_id}_task:run"),
        variants=[Variant(id="only")],
    )
    record = tmp_path / "record"

    result = await run_benchmark_spec(
        spec, experiment_id="exp_value", concurrency_limit=1, recorder=FileRecorder(record)
    )

    assert [run.case_id for run in result.runs] == ["plain_first", case_id, "plain_last"]
    assert all(run.task_result.status is TaskStatus.PASSED for run in result.runs)
    assert (record / "manifest.yaml").is_file()
    assert not (tmp_path / ".record.staging").exists()
    replay_experiment(record)

"""Values a run records as they came: a task's output, a span's input, a tag.

Such a value is typed `Any`, and a run is written as JSON in several places. Pydantic writes
`bytes` as UTF-8 text, so bytes that are not UTF-8, such as an image a tool was called with,
could not be written and the run could not be staged. `RecordedValue` writes those bytes as
their `repr`, which is how a published record already shows them, and everything else as before.
"""

from __future__ import annotations as _annotations

import dataclasses
from typing import Annotated, Any

from pydantic import BaseModel, SerializerFunctionWrapHandler, WrapSerializer


def _is_text(data: bytes) -> bool:
    try:
        data.decode()
    except UnicodeDecodeError:
        return False
    return True


def without_raw_bytes(value: Any) -> Any:
    """`value` with each run of bytes that is not UTF-8 as its `repr`.

    Bytes that are UTF-8 stay bytes, so they are written as the text they always were.
    """

    if isinstance(value, bytes | bytearray | memoryview):
        data = bytes(value)
        return data if _is_text(data) else repr(data)
    if isinstance(value, BaseModel):
        return without_raw_bytes(value.model_dump())
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return without_raw_bytes(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {key: without_raw_bytes(item) for key, item in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [without_raw_bytes(item) for item in value]
    return value


def _write(value: Any, handler: SerializerFunctionWrapHandler) -> Any:
    try:
        return handler(value)
    except UnicodeDecodeError:
        return handler(without_raw_bytes(value))


RecordedValue = Annotated[Any, WrapSerializer(_write, when_used="json")]

__all__ = ("RecordedValue", "without_raw_bytes")

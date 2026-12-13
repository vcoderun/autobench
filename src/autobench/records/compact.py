"""Upgrade an immutable experiment by atomically exchanging complete directories."""

from __future__ import annotations

import ctypes
import os
import shutil
import sys
from pathlib import Path

from autobench.io import dump_yaml, load_yaml
from autobench.records.files import (
    LogicalRecordTarget,
    RecordManifest,
    build_manifest,
    create_temporary_record_directory,
    normalize_logical_path,
    remove_temporary_record_directory,
    sync_directory,
    sync_tree,
)
from autobench.records.models import RECORD_VERSION, ExperimentRecord, RecordingError
from autobench.records.recording import write_published_run
from autobench.records.replay import load_experiment_record, load_run_record
from autobench.records.views import (
    experiment_record_to_yaml_view,
    experiment_summary,
    manifest_payload_from_yaml_view,
    manifest_to_yaml_view,
)


def _size(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def _exchange(left: Path, right: Path) -> None:
    # os.replace cannot overwrite a populated directory. Both platform APIs
    # below swap the names in one operation, including on process termination.
    libc = ctypes.CDLL(None, use_errno=True)
    a, b = os.fsencode(left), os.fsencode(right)
    if sys.platform == "darwin":
        status = libc.renamex_np(a, b, 2)  # RENAME_SWAP
    elif sys.platform == "linux" and hasattr(libc, "renameat2"):
        status = libc.renameat2(-100, a, -100, b, 2)  # AT_FDCWD, RENAME_EXCHANGE
    else:
        raise RecordingError("Atomic directory exchange is unavailable on this platform.")
    if status:
        raise RecordingError(f"Atomic directory exchange failed: {os.strerror(ctypes.get_errno())}")


def _upgrade(source: Path, target: Path, record: ExperimentRecord) -> None:
    for relative in record.run_paths:
        path = normalize_logical_path(relative)
        run = load_run_record(source / path, root_dir=source)
        upgraded = run.model_copy(
            update={"record_version": RECORD_VERSION, "compacted_from": run.record_version}
        )
        write_published_run(upgraded, target / path, root=target)
        if load_run_record(target / path, root_dir=target) != upgraded:
            raise RecordingError(f"Compaction changed run evidence: {path}")

    updated = record.model_copy(
        update={"record_version": RECORD_VERSION, "compacted_from": record.record_version}
    )
    dump_yaml(
        experiment_record_to_yaml_view(updated),
        target / "experiment.yaml",
        schema_name="experiment",
    )
    dump_yaml(experiment_summary(updated), target / "summary.yaml", schema_name="summary")
    if record.manifest_path is not None:
        path = target / normalize_logical_path(record.manifest_path)
        previous = RecordManifest.model_validate(manifest_payload_from_yaml_view(load_yaml(path)))
        targets = {
            item.path: LogicalRecordTarget(path=item.path, kind=item.kind, identity=item.identity)
            for item in previous.files
        }
        manifest = build_manifest(target, experiment_id=record.experiment_id, targets=targets)
        dump_yaml(manifest_to_yaml_view(manifest), path, schema_name="manifest")
    if load_experiment_record(target) != updated:
        raise RecordingError("Compaction changed experiment evidence.")


def compact_record(root: Path) -> tuple[int, int]:
    if root.is_symlink() or any(path.is_symlink() for path in root.rglob("*")):
        raise RecordingError("Cannot compact records containing symbolic links.")
    root = root.resolve()
    record = load_experiment_record(root)
    before = _size(root)
    if record.record_version == RECORD_VERSION:
        return before, before
    target = create_temporary_record_directory(root)
    try:
        shutil.copytree(root, target, dirs_exist_ok=True)
        _upgrade(root, target, record)
        after = _size(target)
        sync_tree(target)
        _exchange(root, target)
        sync_directory(root.parent)
        return before, after
    finally:
        remove_temporary_record_directory(target)

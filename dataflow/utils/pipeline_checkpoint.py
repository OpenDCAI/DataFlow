"""Opt-in local JSONL/CSV batch commits, isolated from legacy cursors."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import pandas as pd


LOCK_NAME = ".lock"
MANIFEST_NAME = "manifest.json"
BATCH_CHECKPOINT_FORMATS = frozenset({"jsonl", "csv"})
WHOLE_FILE_CHECKPOINT_FORMATS = frozenset(
    {"json", "jsonl", "csv", "parquet", "pickle", "xlsx"}
)


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_digest(value):
    encoded = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=".state-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        if os.name != "nt":
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def check_metadata_path(pipeline, path):
    """Check before opening metadata files, including the lock written on Windows."""
    from dataflow.utils.storage import FileStorage, LazyFileStorage, _check_source_path, _same_file

    for node in pipeline.op_nodes_list:
        storage = node.storage
        if not isinstance(storage, (FileStorage, LazyFileStorage)):
            continue
        _check_source_path(storage.first_entry_file_name, path)
        output = storage._get_cache_file_path(storage.operator_step + 1)
        if _same_file(output, path):
            raise ValueError("Checkpoint metadata conflicts with a storage output")


@contextmanager
def state_lock(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / LOCK_NAME).open("a+") as stream:
        if os.name == "nt":
            import msvcrt
            stream.write(" ")
            stream.flush()
            stream.seek(0)
            acquire = lambda: msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            release = lambda: (stream.seek(0), msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1))
        else:
            import fcntl
            acquire = lambda: fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            release = lambda: fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        try:
            acquire()
        except OSError as exc:
            raise ValueError("Checkpoint directory is already in use") from exc
        try:
            yield
        finally:
            release()


class PipelineCheckpoint:
    """Persist the committed cursor and output offsets for one local run."""

    def __init__(self, pipeline, directory, batch_size, config, streaming=None):
        from dataflow.utils.storage import BatchedFileStorage, FileStorage

        # ``streaming`` is retained for callers that used the v1 constructor;
        # the unified identity no longer depends on the reader strategy.
        del streaming
        if batch_size is not None and (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size <= 0
        ):
            raise ValueError("Enhanced checkpoints require a positive batch_size or None")
        if not isinstance(config, dict):
            raise ValueError("checkpoint_config must declare prompt/model/operator configuration")
        nodes = [node for node in pipeline.op_nodes_list if node.op_obj is not None]
        if not nodes:
            raise ValueError("Checkpoint pipeline must contain an operator")
        output_formats = [node.storage.cache_type for node in nodes]
        if batch_size is None:
            valid_storage = all(type(node.storage) is FileStorage for node in nodes)
            valid_formats = all(
                node.storage.cache_type in WHOLE_FILE_CHECKPOINT_FORMATS
                for node in nodes
            )
        else:
            valid_storage = all(
                isinstance(node.storage, BatchedFileStorage) for node in nodes
            )
            valid_formats = all(
                node.storage.cache_type in BATCH_CHECKPOINT_FORMATS for node in nodes
            )
        if not valid_storage or not valid_formats:
            raise ValueError(
                "Enhanced checkpoints require standard local FileStorage for "
                "whole-file runs or BatchedFileStorage for JSONL/CSV batches"
            )
        source = Path(nodes[0].storage.first_entry_file_name).resolve()
        source_format = source.suffix.lower().lstrip(".")
        allowed_source_formats = (
            WHOLE_FILE_CHECKPOINT_FORMATS
            if batch_size is None
            else BATCH_CHECKPOINT_FORMATS
        )
        if not source.is_file() or source_format not in allowed_source_formats:
            raise ValueError(
                "Enhanced checkpoints require a supported local source format"
            )
        if any(Path(node.storage.first_entry_file_name).resolve() != source for node in nodes):
            raise ValueError("Enhanced checkpoints require a single input source")
        self.outputs = [
            Path(node.storage._get_cache_file_path(node.storage.operator_step + 1)).resolve()
            for node in nodes
        ]
        if len(set(self.outputs)) != len(self.outputs) or source in self.outputs:
            raise ValueError("Checkpoint outputs must be distinct from each other and the source")
        # Different names can still refer to the same file via a hard link.
        if any(path.exists() and path.samefile(source) for path in self.outputs):
            raise ValueError("Checkpoint output must be distinct from the input source")
        self.path = Path(directory).resolve() / MANIFEST_NAME
        check_metadata_path(pipeline, self.path)
        self.source = source
        self.source_stat = (source.stat().st_size, source.stat().st_mtime_ns, source.stat().st_ino)
        self.source_digest = file_digest(source)
        policy = (
            nodes[0].storage.jsonl_read_policy
            if source_format == "jsonl"
            else None
        )
        identity_payload = {
            "source": str(source), "sha256": self.source_digest,
            "batch_size": batch_size, "config": config,
            "formats": {"source": source_format, "outputs": output_formats},
            "operators": [
                {
                    "type": type(node.op_obj).__module__ + "." + type(node.op_obj).__name__,
                    "args": node.kwargs,
                }
                for node in nodes
            ],
            "outputs": list(map(str, self.outputs)),
            "read_policy": {
                "type": type(policy).__name__,
                "errors_path": str(policy.errors_path) if policy is not None else None,
            },
        }
        self.identity = canonical_digest(identity_payload)
        # v1 manifests included the implementation-specific streaming flag in
        # their identity.  Accept both historical values while migrating the
        # manifest to the unified execution identity below.
        # Manifests produced by #583 did not include format metadata and used
        # two different reader-policy encodings. Accept them once and migrate
        # to the unified identity above on the next successful initialization.
        legacy_identity_payload = {
            key: value
            for key, value in identity_payload.items()
            if key != "formats"
        }
        legacy_identity_payload_without_formats = dict(legacy_identity_payload)
        legacy_identity_payload["read_policy"] = type(policy).__name__
        self.legacy_identities = {
            canonical_digest({**legacy_identity_payload, "streaming": value})
            for value in (False, True)
        }
        self.legacy_identities.add(
            canonical_digest(legacy_identity_payload)
        )
        self.legacy_identities.add(
            canonical_digest(legacy_identity_payload_without_formats)
        )
        expected_files = {str(path): None for path in self.outputs}
        if self.path.exists():
            try:
                self.state = json.loads(self.path.read_text(encoding="utf-8"))
                if not isinstance(self.state, dict) or not isinstance(
                    self.state.get("files"), dict
                ):
                    raise ValueError("Invalid checkpoint manifest")
                if self.state["version"] != 1 or self.state["identity"] not in {
                    self.identity, *self.legacy_identities
                }:
                    raise ValueError(
                        "Input or pipeline configuration changed; "
                        "use a new checkpoint directory"
                    )
                if self.state["identity"] != self.identity:
                    self.state["identity"] = self.identity
                    atomic_json(self.path, self.state)
                if set(self.state["files"]) != set(expected_files):
                    raise ValueError("Checkpoint output paths do not match")
                for key in ("step", "batch"):
                    if type(self.state[key]) is not int or self.state[key] < 0:
                        raise ValueError("Invalid checkpoint cursor")
                if self.state["step"] > len(nodes) or (
                    self.state["step"] == len(nodes) and self.state["batch"] != 0
                ):
                    raise ValueError("Invalid checkpoint step")
                if batch_size is None and self.state["batch"] != 0:
                    raise ValueError("Whole-file checkpoints cannot contain a batch cursor")
                for size in self.state["files"].values():
                    if size is not None and (type(size) is not int or size < 0):
                        raise ValueError("Invalid committed output size")
                for index, path in enumerate(self.outputs):
                    active_output = index < self.state["step"] or (
                        index == self.state["step"] and self.state["batch"] > 0
                    )
                    if active_output and self.state["files"][str(path)] is None:
                        raise ValueError(
                            "Checkpoint cursor references an uncommitted output"
                        )
            except (KeyError, TypeError, json.JSONDecodeError) as exc:
                raise ValueError("Invalid checkpoint manifest") from exc
        else:
            if any(path.exists() for path in self.outputs):
                raise ValueError(
                    "Output files already exist without an enhanced checkpoint; "
                    "use a new cache directory"
                )
            self.state = {
                "version": 1,
                "identity": self.identity,
                "step": 0,
                "batch": 0,
                "files": expected_files,
            }
            atomic_json(self.path, self.state)
        # Validate every committed file before changing any uncommitted tail.
        for path in self.outputs:
            size = self.state["files"][str(path)]
            if size is not None and (not path.exists() or path.stat().st_size < size):
                raise ValueError(f"Committed output is missing or shorter than checkpoint: {path}")
        for path in self.outputs:
            size = self.state["files"][str(path)]
            if size is None and path.exists():
                path.unlink()
            elif size is not None and path.stat().st_size > size:
                with path.open("r+b") as stream:
                    stream.truncate(size)
                    stream.flush()
                    os.fsync(stream.fileno())

    def commit(self, step, batch):
        stat = self.source.stat()
        if (stat.st_size, stat.st_mtime_ns, stat.st_ino) != self.source_stat:
            raise ValueError("Input changed while running; checkpoint was not advanced")
        files = {}
        for path in self.outputs:
            if path.exists():
                # Windows FlushFileBuffers requires a writable handle. r+b
                # preserves committed bytes while allowing fsync on every OS.
                with path.open("r+b") as stream:
                    os.fsync(stream.fileno())
                files[str(path)] = path.stat().st_size
            else:
                files[str(path)] = None
        state = {**self.state, "step": step, "batch": batch, "files": files}
        atomic_json(self.path, state)
        self.state = state


def _require_output(storage) -> None:
    output = Path(storage._get_cache_file_path(storage.operator_step + 1))
    if not output.exists():
        raise ValueError("Checkpoint operators must write their output through Storage")


def run_checkpointed_pipeline(pipeline, directory, batch_size, config, streaming=None):
    """Run transactional local batches or whole-file stages.

    External side effects performed by an operator are outside the checkpoint
    transaction and may be repeated when an uncommitted batch is retried.
    """
    from dataflow.utils.storage import _same_file

    directory = Path(directory)
    lock = directory / LOCK_NAME
    check_metadata_path(pipeline, lock)
    if _same_file(lock, directory / MANIFEST_NAME):
        raise ValueError("Checkpoint lock conflicts with the manifest")
    with state_lock(directory):
        checkpoint = PipelineCheckpoint(
            pipeline, directory, batch_size, config, streaming
        )
        resume_step, resume_batch = checkpoint.state["step"], checkpoint.state["batch"]
        resources = []
        try:
            for index, node in enumerate(pipeline.op_nodes_list):
                step = index - 1
                if node.op_obj is None or step < resume_step:
                    continue
                storage = node.storage
                start = resume_batch if step == resume_step else 0
                if hasattr(storage, "_dataframe_buffer"):
                    storage._dataframe_buffer.clear()
                if node.llm_serving is not None and all(
                    node.llm_serving is not resource for resource in resources
                ):
                    resources.append(node.llm_serving)
                if batch_size is None:
                    try:
                        node.op_obj.run(storage=storage, **node.kwargs)
                        _require_output(storage)
                        checkpoint.commit(step + 1, 0)
                    finally:
                        if hasattr(node.op_obj, "shutdown"):
                            node.op_obj.shutdown()
                    continue

                storage.batch_size = batch_size
                batches = storage.iter_batches()
                processed = 0
                for batch, frame in enumerate(batches):
                    processed += 1
                    if batch < start:
                        continue
                    storage.batch_step = batch
                    storage._active_batch = frame
                    try:
                        node.op_obj.run(storage=storage, **node.kwargs)
                        _require_output(storage)
                        checkpoint.commit(step, batch + 1)
                    finally:
                        storage._active_batch = None
                if start > processed:
                    raise ValueError("Checkpoint batch exceeds the current input")
                if processed == 0:
                    # Materialize empty output so downstream steps have an input.
                    storage.batch_step = 0
                    storage._active_batch = pd.DataFrame()
                    try:
                        node.op_obj.run(storage=storage, **node.kwargs)
                        _require_output(storage)
                    finally:
                        storage._active_batch = None
                if hasattr(node.op_obj, "shutdown"):
                    node.op_obj.shutdown()
                checkpoint.commit(step + 1, 0)
        finally:
            for node in pipeline.op_nodes_list:
                if node.storage is not None and hasattr(node.storage, "_active_batch"):
                    node.storage._active_batch = None
                if node.storage is not None and hasattr(node.storage, "_current_streaming_chunk"):
                    node.storage._current_streaming_chunk = None
            for resource in resources:
                resource.cleanup()

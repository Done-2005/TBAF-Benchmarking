"""Run identity and integrity records.

Every TBAF run writes a record containing the config hash, code hash,
tokenizer identity hashes, corpus manifest hash, environment, hardware,
command, exit code, timestamps and run ID. This module builds those records
and guarantees that failures are recorded rather than suppressed.
"""
from __future__ import annotations

import datetime as _dt
import traceback
import uuid
from pathlib import Path
from typing import Any

from .environment import collect_environment, collect_hardware, utc_now
from .hashing import sha256_json


def new_run_id(prefix: str = "tbaf") -> str:
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}-{stamp}-{uuid.uuid4().hex[:8]}"


def build_run_record(
    *,
    run_id: str,
    module: str,
    command: list[str] | str,
    config: Any,
    code_hash: str,
    corpus_manifest_hash: str | None,
    tokenizer_identity_hashes: dict[str, str] | None,
    project_root: str | Path,
    started_at: str,
    finished_at: str | None = None,
    exit_code: int | None = None,
    status: str = "running",
    error: dict[str, Any] | None = None,
    notes: list[str] | None = None,
    record_environment: bool = True,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "schema": "tbaf.run_record.v1",
        "run_id": run_id,
        "module": module,
        "status": status,
        "command": command,
        "started_at": started_at,
        "finished_at": finished_at or utc_now(),
        "exit_code": exit_code,
        "config": config,
        "config_sha256": sha256_json(config),
        "code_sha256": code_hash,
        "corpus_manifest_sha256": corpus_manifest_hash,
        "tokenizer_identity_sha256": tokenizer_identity_hashes,
        "project_root": str(Path(project_root).resolve()),
        "notes": notes or [],
        "error": error,
    }
    if record_environment:
        record["environment"] = collect_environment(project_root)
        record["hardware"] = collect_hardware()
    return record


def failure_details(exc: BaseException) -> dict[str, Any]:
    return {
        "type": type(exc).__name__,
        "message": str(exc),
        "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
    }


class RunRecorder:
    """Context manager that produces a run record even when the body fails."""

    def __init__(self, module: str, command: list[str] | str, project_root: str | Path) -> None:
        self.module = module
        self.command = command
        self.project_root = Path(project_root)
        self.run_id = new_run_id(module)
        self.started_at = utc_now()
        self.status = "running"
        self.error: dict[str, Any] | None = None
        self.exit_code: int | None = None
        self.notes: list[str] = []

    def note(self, message: str) -> None:
        self.notes.append(message)

    def finish(
        self,
        *,
        config: Any,
        code_hash: str,
        corpus_manifest_hash: str | None,
        tokenizer_identity_hashes: dict[str, str] | None,
        status: str | None = None,
        exit_code: int | None = None,
    ) -> dict[str, Any]:
        return build_run_record(
            run_id=self.run_id,
            module=self.module,
            command=self.command,
            config=config,
            code_hash=code_hash,
            corpus_manifest_hash=corpus_manifest_hash,
            tokenizer_identity_hashes=tokenizer_identity_hashes,
            project_root=self.project_root,
            started_at=self.started_at,
            exit_code=exit_code if exit_code is not None else self.exit_code,
            status=status or self.status,
            error=self.error,
            notes=self.notes,
        )

    def __enter__(self) -> "RunRecorder":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc is not None:
            self.status = "failed"
            self.error = failure_details(exc)
            self.exit_code = 1
            return False
        if self.status == "running":
            self.status = "succeeded"
            self.exit_code = 0 if self.exit_code is None else self.exit_code
        return False

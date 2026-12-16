"""Hashing helpers.

Canonical hashing rules are part of the reproducibility contract:

* JSON is hashed over UTF-8 of ``json.dumps(obj, sort_keys=True,
  separators=(",", ":"), ensure_ascii=False)``.
* Code hashing walks a fixed, sorted set of extensions and excludes evidence,
  caches, and the manifest itself.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

CHUNK = 1024 * 1024

CODE_EXTENSIONS = {".py", ".json", ".md", ".toml", ".txt", ".cfg", ".ini"}
CODE_EXCLUDE_DIRS = {
    "evidence",
    "__pycache__",
    ".pytest_cache",
    ".git",
    ".mypy_cache",
    ".ruff_cache",
}
CODE_EXCLUDE_PREFIXES = ("corpus/data/",)
CODE_EXCLUDE_RELATIVE = {
    "reports/TBAF_REPORT.md",
    "reports/ACCEPTANCE.md",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | Path) -> str:
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_json(obj: Any) -> str:
    return sha256_text(canonical_json(obj))


def file_record(path: str | Path, root: str | Path | None = None) -> dict[str, Any]:
    path = Path(path)
    if root is not None:
        try:
            display = path.resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            display = str(path.resolve())
    else:
        display = str(path)
    return {
        "path": display,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def hash_manifest(paths: Iterable[str | Path], root: str | Path | None = None) -> dict[str, Any]:
    files = [file_record(path, root=root) for path in paths]
    files.sort(key=lambda item: item["path"])
    digest = hashlib.sha256()
    for item in files:
        digest.update(f"{item['sha256']}  {item['path']}\n".encode("utf-8"))
    return {"sha256": digest.hexdigest(), "files": files}


def compute_code_hash(project_root: str | Path) -> dict[str, Any]:
    """Hash source, schemas, docs and configuration files of the project.

    Evidence outputs and vendored corpus data are excluded: they are covered by
    their own manifests.
    """
    root = Path(project_root).resolve()
    selected: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        parts = set(rel.split("/"))
        if parts & CODE_EXCLUDE_DIRS:
            continue
        if rel.startswith(CODE_EXCLUDE_PREFIXES):
            continue
        if rel in CODE_EXCLUDE_RELATIVE:
            continue
        if path.name == "MANIFEST.sha256":
            continue
        if path.suffix.lower() not in CODE_EXTENSIONS:
            continue
        selected.append(path)
    record = hash_manifest(selected, root=root)
    record["root"] = str(root)
    record["rules"] = {
        "extensions": sorted(CODE_EXTENSIONS),
        "excluded_dirs": sorted(CODE_EXCLUDE_DIRS),
        "excluded_prefixes": list(CODE_EXCLUDE_PREFIXES),
        "excluded_files": ["MANIFEST.sha256"],
        "excluded_relative": sorted(CODE_EXCLUDE_RELATIVE),
    }
    return record


def write_manifest(path: str | Path, files: Sequence[str | Path], root: str | Path | None = None) -> dict[str, Any]:
    """Write a ``sha256  relative/path`` manifest and return its record."""
    path = Path(path)
    root_path = Path(root) if root is not None else path.parent
    records = []
    for item in files:
        item_path = Path(item)
        if not item_path.is_absolute():
            item_path = root_path / item_path
        rel = item_path.resolve().relative_to(root_path.resolve()).as_posix()
        records.append((sha256_file(item_path), rel))
    records.sort(key=lambda pair: pair[1])
    text = "".join(f"{digest}  {rel}\n" for digest, rel in records)
    path.write_text(text, encoding="utf-8", newline="\n")
    return {"path": str(path), "entries": len(records), "sha256": sha256_file(path)}

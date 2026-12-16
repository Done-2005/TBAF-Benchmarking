"""Deterministic JSON/CSV input and output helpers.

Raw machine-readable outputs are the source of truth in TBAF. This module
guarantees stable formatting (sorted keys, UTF-8, LF, trailing newline) so that
hashes are reproducible across runs and platforms.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .hashing import sha256_file, sha256_text


def write_json(path: str | Path, obj: Any, *, indent: int = 2) -> dict[str, Any]:
    """Write ``obj`` as canonical UTF-8 JSON and return a file record."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=indent, sort_keys=True, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_text(text + "\n"),
    }


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(
    path: str | Path,
    rows: Iterable[Mapping[str, Any]],
    fieldnames: Sequence[str] | None = None,
    *,
    none_token: str = "",
) -> dict[str, Any]:
    """Write rows as UTF-8 CSV with LF endings and a stable column order.

    ``None`` values are written using ``none_token``. Absent measurements must be
    represented explicitly by the caller (for example ``NOT MEASURED`` in a
    sibling status column); this helper never invents values.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    materialized = [dict(row) for row in rows]
    if fieldnames is None:
        seen: list[str] = []
        for row in materialized:
            for key in row:
                if key not in seen:
                    seen.append(key)
        fieldnames = seen
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(fieldnames),
            extrasaction="raise",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in materialized:
            writer.writerow({key: (none_token if row.get(key) is None else row.get(key)) for key in fieldnames})
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "rows": len(materialized),
        "sha256": sha256_file(path),
    }


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))

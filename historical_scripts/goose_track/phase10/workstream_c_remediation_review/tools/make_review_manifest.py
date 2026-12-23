#!/usr/bin/env python3
"""Create a self-excluding SHA-256 manifest for the C-R1 review package.

Excludes:
  - SHA256SUMS.txt (the manifest itself)
  - __pycache__/ and *.pyc

Format: "<sha256>  <path relative to this directory>" (lowercase hex).
"""
from __future__ import annotations

import hashlib
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "SHA256SUMS.txt"


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def include(p: pathlib.Path) -> bool:
    if not p.is_file():
        return False
    if p == OUT:
        return False
    parts = set(p.relative_to(ROOT).parts)
    if "__pycache__" in parts:
        return False
    if p.suffix == ".pyc":
        return False
    return True


def main() -> int:
    files = sorted(p for p in ROOT.rglob("*") if include(p))
    lines = []
    for p in files:
        rel = p.relative_to(ROOT).as_posix()
        lines.append(f"{sha256_file(p)}  {rel}")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT.name}: {len(lines)} files hashed (manifest self-excluded)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Generate MANIFEST.sha256 for the remediation evidence directory.

Walks the directory, excludes .git/, __pycache__/, *.pyc, and MANIFEST.sha256
itself, sorts by POSIX-style relative path, and writes "<sha256>  <relpath>" lines.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "MANIFEST.sha256"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    entries = []
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith(".git/"):
            continue
        if "__pycache__/" in rel or rel.endswith(".pyc"):
            continue
        if rel == "MANIFEST.sha256":
            continue
        entries.append((rel, sha256(p)))
    entries.sort(key=lambda t: t[0])
    lines = [f"{h}  {rel}" for rel, h in entries]
    MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {MANIFEST} with {len(lines)} entries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

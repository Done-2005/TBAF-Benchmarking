"""Build a self-excluding SHA-256 manifest for the Workstream C evidence tree.

Every file under workstream_c/ is hashed except the manifest file itself
(SHA256SUMS.txt). Paths are relative to workstream_c/ and use forward slashes.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
OUT = WS / "SHA256SUMS.txt"
SELF_NAMES = {OUT.name}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(65536), b""):
            h.update(c)
    return h.hexdigest()


def main() -> None:
    files = []
    for p in sorted(WS.rglob("*")):
        if not p.is_file():
            continue
        if p.name in SELF_NAMES and p.parent == WS:
            continue
        files.append(p)
    lines = []
    for p in files:
        rel = str(p.relative_to(WS)).replace("\\", "/")
        lines.append(f"{sha256_file(p)}  {rel}")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT.name}: {len(lines)} files hashed (manifest self-excluded)")


if __name__ == "__main__":
    main()

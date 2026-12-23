"""Build and verify the self-excluding Workstream B SHA-256 manifest."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
MANIFEST = WS / "WORKSTREAM_B_MANIFEST.sha256"
VERIFICATION = WS / "MANIFEST_VERIFICATION.json"
EXCLUDE = {MANIFEST.name, VERIFICATION.name}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(65536), b""):
            h.update(c)
    return h.hexdigest()


files = sorted([p for p in WS.rglob("*") if p.is_file() and p.name not in EXCLUDE],
               key=lambda p: p.relative_to(WS).as_posix())
lines = [f"{sha256_file(p)}  {p.relative_to(WS).as_posix()}" for p in files]
MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

bad = []
verified = 0
for line in MANIFEST.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    digest, rel = line.split("  ", 1)
    p = WS / rel
    if not p.exists():
        bad.append({"path": rel, "reason": "missing"})
        continue
    actual = sha256_file(p)
    if actual.lower() != digest.lower():
        bad.append({"path": rel, "reason": "hash_mismatch", "expected": digest, "actual": actual})
    else:
        verified += 1

rec = {
    "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "algorithm": "sha256",
    "manifest": MANIFEST.name,
    "self_excluded": True,
    "excluded_files": sorted(EXCLUDE),
    "entry_count": len(lines),
    "verified_ok": verified,
    "bad": bad,
    "all_ok": not bad and verified == len(lines),
    "note": (
        "Manifest covers every file in the workstream_b package except the manifest "
        "itself and this verification attestation."
    ),
}
VERIFICATION.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8", newline="\n")
print(json.dumps({"ok": rec["all_ok"], "entry_count": rec["entry_count"],
                  "verified_ok": verified, "bad": bad[:5]}))

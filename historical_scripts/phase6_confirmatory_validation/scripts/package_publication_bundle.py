"""Package Phase 6 + consolidated historical evidence into a staged publication bundle.

Includes full SHA-256 verification and strict separation of:
- RTF 0.2.1 (MIT, official Copy-3 release)
- NRTF Clean-Room Prototype (explicitly labeled NON-CANONICAL / internal research)
- Confirmatory Phase 6 results, historical Phase 3/4H/5/5B records, and 300 DPI figures.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import shutil
from pathlib import Path

P6 = Path(r"C:\Users\Done m s\RTF-V5\TBAF_PHASE6_CONFIRMATORY_VALIDATION_001")
BUNDLE = P6 / "publication_bundle"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_tree_files(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    for p in src.rglob("*"):
        if p.is_file():
            rel = p.relative_to(src)
            out = dst / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, out)


def main() -> None:
    if BUNDLE.exists():
        shutil.rmtree(BUNDLE)
    BUNDLE.mkdir(parents=True, exist_ok=True)

    for folder in ["configs", "historical_evidence", "results", "figures", "reports", "scripts", "manifests"]:
        copy_tree_files(P6 / folder, BUNDLE / folder)

    readme = f"""# RTF & NRTF Research Validation and Historical Evidence Bundle

Generated: `{datetime.datetime.now().isoformat(timespec="seconds")}`

## Scope & Contract Boundaries
- **RTF (`relational-token-framework` 0.2.1, MIT):** Official Copy-3 `[T,R,V]` typed-atom tokenizer. Structured round-trip is exact; raw source-text round-trip is **not supported** by contract, and Bits-Per-Byte (`BPB`) is marked `NOT COMPARABLE` without a lossless original-byte likelihood mapping.
- **NRTF (`nrtf-aww-cleanroom-prototype` 0.1.0):** Explicitly labeled **NON-CANONICAL PROTOTYPE** (`G1`/`G4` unresolved). Original `nrtf-aww-experiment 0.1.0` failed Phase 3 installation (`AWW-WHL-INST-01`) and remains excluded/blocked.
- **Baselines:** `BYTE_260` (lossless UTF-8) and `BPE_2K` (ByteLevel BPE, vocab 2,048), both with `MEASURED` lossless `BPB`.
- **No Unfounded Superiority Claims:** Results are reported with exact per-seed records, 95% bootstrap CIs, Holm-corrected tests within endpoint families, and explicit stream-dependence caveats.

## Contents
- `configs/`: Locked Phase 6 preregistration + `.sha256` + 50-run matrix.
- `historical_evidence/`: Reconciled Phase 3, Phase 4H, Phase 5 (with init defect root-cause), and Phase 5B (with exact 1,000-doc `A0` BPB recomputation).
- `results/`: CPU tokenizer benchmark across GSM8K, CPython Stdlib (PSFL), and MBPP; Toyc-style scaling/variance/speedup CSV+JSON; 50-run Phase 6 results & statistical bundle.
- `figures/`: Publication-quality SVG, 300 DPI PNG, and CSV source data for Figs 1–9 (compression, contracts, init defect vs fix, LM performance, gap/throughput, Renyi Pareto, CPU scaling/speedup, learning curves, and pipeline diagram).
- `reports/`: Master validation report (`PHASE6_RESEARCH_VALIDATION_REPORT.md`).
- `MANIFEST.sha256`: Complete cryptographic integrity manifest for every file in this bundle.
"""
    (BUNDLE / "README.md").write_text(readme, encoding="utf-8")

    # Build MANIFEST.sha256 across all files in BUNDLE
    entries = []
    for p in sorted(BUNDLE.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.sha256":
            rel = p.relative_to(BUNDLE).as_posix()
            entries.append((sha256_file(p), rel, p.stat().st_size))

    (BUNDLE / "MANIFEST.sha256").write_text(
        "".join(f"{h}  {rel}\n" for h, rel, _ in entries), encoding="utf-8"
    )
    (BUNDLE / "BUNDLE_INDEX.json").write_text(
        json.dumps(
            {
                "generated": datetime.datetime.now().isoformat(timespec="seconds"),
                "file_count": len(entries),
                "files": [{"path": rel, "sha256": h, "bytes": sz} for h, rel, sz in entries],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Packaged {len(entries)} files into {BUNDLE} with MANIFEST.sha256")


if __name__ == "__main__":
    main()

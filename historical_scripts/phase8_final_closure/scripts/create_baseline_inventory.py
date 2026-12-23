"""Stage 1: Establish protected historical baseline inventory & Git state for Phase 8."""
from __future__ import annotations

import datetime
import hashlib
import json
import subprocess
from pathlib import Path

WS = Path(r"C:\Users\Done m s\RTF-V5")
P8 = WS / "TBAF_PHASE8_FINAL_CLOSURE_001"
P8.mkdir(parents=True, exist_ok=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


PROTECTED_GLOBS = [
    ("RTF_0_2_1_SOURCE", WS / "packages/relational_token_framework"),
    ("NRTF_0_1_0_SOURCE", WS / "NRTF_AWW_CLEANROOM_IMPLEMENTATION_001"),
    ("PHASE6_ORIG_REPORTS_AND_CONFIGS", WS / "TBAF_PHASE6_CONFIRMATORY_VALIDATION_001/configs"),
    ("PHASE6_ORIG_AUDIT", WS / "TBAF_PHASE6_CONFIRMATORY_VALIDATION_001/PHASE6_AUDIT_FINDINGS.json"),
    ("PHASE6_REMEDIATION_MANIFEST", WS / "TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001/PHASE6_REMEDIATION_MANIFEST.sha256"),
    ("PHASE6_REMEDIATION_REPORT", WS / "TBAF_PHASE6_SCIENTIFIC_REMEDIATION_001/PHASE6_REMEDIATION_REPORT.md"),
    ("PHASE7_IMPROVEMENT_MANIFEST", WS / "TBAF_PHASE7_RTF_NRTF_IMPROVEMENT_001/PHASE7_MANIFEST.sha256"),
    ("PHASE7_RTF_V0_3_0_SOURCE", WS / "TBAF_PHASE7_RTF_NRTF_IMPROVEMENT_001/packages/rtf_v0_3_0"),
    ("PHASE7_NRTF_V0_2_0_SOURCE", WS / "TBAF_PHASE7_RTF_NRTF_IMPROVEMENT_001/packages/nrtf_v0_2_0"),
]


def main() -> None:
    protected_records = []
    for label, target in PROTECTED_GLOBS:
        if target.is_file():
            protected_records.append({
                "group": label,
                "path": str(target.relative_to(WS).as_posix()),
                "sha256": sha256_file(target),
                "bytes": target.stat().st_size,
            })
        elif target.is_dir():
            for p in sorted(target.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                    protected_records.append({
                        "group": label,
                        "path": str(p.relative_to(WS).as_posix()),
                        "sha256": sha256_file(p),
                        "bytes": p.stat().st_size,
                    })

    # Inspect remote GitHub heads
    remotes = {}
    for name, url in [
        ("RTF-NRTF-Tokenizer", "https://github.com/Done-2005/RTF-NRTF-Tokenizer.git"),
        ("TBAF-Evidence", "https://github.com/Done-2005/TBAF-Evidence.git"),
        ("TBAF-Benchmarking", "https://github.com/Done-2005/TBAF-Benchmarking.git"),
    ]:
        out = subprocess.check_output(["git", "ls-remote", url, "HEAD"], text=True).strip()
        remotes[name] = {"url": url, "head": out.split()[0] if out else None}

    inv = {
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "phase": "PHASE8",
        "workspace_root": str(WS),
        "protected_file_count": len(protected_records),
        "protected_files": protected_records,
        "remote_git_heads": remotes,
        "phase5_5b_status": "Historical Phase 5 & Phase 5B directories preserved in read-only workspace outside Phase 8.",
    }
    out_p = P8 / "baseline_protected_inventory.json"
    out_p.write_text(json.dumps(inv, indent=2), encoding="utf-8")
    print("WROTE", out_p, "protected_files=", len(protected_records))


if __name__ == "__main__":
    main()

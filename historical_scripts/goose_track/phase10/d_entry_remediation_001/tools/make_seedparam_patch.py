#!/usr/bin/env python3
"""
Generate a seed-parameterized copy of the recorded Stage D Goose training
programs, without modifying the originals.

Original programs hardcode `tf_init_params(cfg, 42)`. This produces a copy that
reads an optional integer seed from the first command-line argument (default 42,
preserving current behavior). Validated separately with `goose check`, which
parse/typechecks and runs nothing.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-d", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    sd = Path(args.stage_d)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for name in ("nrtf", "rtf"):
        src_path = sd / "logs" / f"train_{name}" / "train.goose"
        src = src_path.read_text(encoding="utf-8")
        orig_sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
        if "import math;" not in src:
            raise SystemExit(f"{name}: anchor 'import math;' not found")
        patched = src.replace("import math;", "import math;\nimport os;", 1)
        old = "var p = tf_init_params(cfg, 42);"
        new = (
            "var seed:i64 = 42;\n"
            "    let a = args();\n"
            "    if a.len > 1 { let s, ok = parse_int(a[1]); if ok { seed = s; } }\n"
            '    print("SEED_USED=", seed);\n'
            "    var p = tf_init_params(cfg, seed);"
        )
        if old not in patched:
            raise SystemExit(f"{name}: anchor seed line not found")
        patched = patched.replace(old, new, 1)
        out_path = outdir / f"train_{name}.seedparam.goose"
        out_path.write_text(patched, encoding="utf-8", newline="\n")
        print(
            f"{name}: original_sha256={orig_sha} "
            f"patched_sha256={hashlib.sha256(patched.encode('utf-8')).hexdigest()} "
            f"path={out_path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

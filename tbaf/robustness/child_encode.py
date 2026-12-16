"""Child process used for cross-process determinism checks.

Prints one JSON object to stdout. Any other output is treated as noise by the
parent, which also records the child's exit code and stderr.
"""
from __future__ import annotations

import argparse
import json
import sys

from tbaf_common.context import load_context
from tbaf_common.documents import documents_for_split
from robustness.probes import PROBE_TEXT, hash_ids
from tokenizer_adapters.registry import load_adapter


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--arm-id", required=True)
    args = parser.parse_args(argv)

    ctx = load_context(args.project_root, hash_code=False)
    definition = next(
        (item for item in ctx.config["arms"] if item["arm_id"] == args.arm_id),
        None,
    )
    if definition is None:
        print(json.dumps({"status": "ERROR", "message": f"unknown arm id: {args.arm_id}"}))
        return 2

    with load_adapter(ctx, definition) as adapter:
        adapter.fit(documents_for_split(ctx, ctx.config["fitting"]["split"]))
        ids = adapter.encode(PROBE_TEXT)
    print(
        json.dumps(
            {
                "status": "ok",
                "arm_id": args.arm_id,
                "tokens": len(ids),
                "ids_sha256": hash_ids(ids),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

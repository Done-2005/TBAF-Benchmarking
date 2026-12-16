"""Tokenizer-identity evidence generation."""
from __future__ import annotations

from typing import Any

from tbaf_common.context import Context
from tbaf_common.jsonio import write_json
from tokenizer_adapters.registry import build_identity


def run(ctx: Context, run_id: str) -> dict[str, Any]:
    payload = build_identity(ctx, run_id)
    write_json(ctx.evidence_path("tokenizer_identity", "tokenizer_identity.json"), payload)
    return payload

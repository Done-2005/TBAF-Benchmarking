"""Adapter registry and tokenizer-identity evidence.

Identity is built by explicitly loading, hash-verifying and fitting each
configured tokenizer. Failures are recorded per arm; a failed required arm
makes the identity document ``PARTIAL``. There is no fallback.
"""
from __future__ import annotations

from typing import Any

from tbaf_common.context import Context
from tbaf_common.documents import documents_for_split
from tbaf_common.errors import AdapterLoadError
from tbaf_common.hashing import sha256_file, sha256_json
from tbaf_common.integrity import input_record, seal
from tbaf_common.runrecord import failure_details
from tokenizer_adapters.aww_adapter import AWWWheelAdapter
from tokenizer_adapters.base import TokenizerAdapter
from tokenizer_adapters.local_refs import ByteBpeAdapter, CharAdapter
from tokenizer_adapters.rtf_adapter import RTFWheelAdapter

FACTORIES = {
    "rtf_wheel": RTFWheelAdapter,
    "aww_wheel": AWWWheelAdapter,
    "bpe_local": ByteBpeAdapter,
    "char_local": CharAdapter,
}


def load_adapter(ctx: Context, definition: dict[str, Any]) -> TokenizerAdapter:
    factory = FACTORIES.get(definition["adapter"])
    if factory is None:
        raise AdapterLoadError(f"unknown adapter type: {definition['adapter']!r}")
    return factory(definition, ctx)


def arm_definitions(ctx: Context) -> list[dict[str, Any]]:
    return list(ctx.config["arms"])


def training_documents(ctx: Context) -> list[str]:
    return documents_for_split(ctx, ctx.config["fitting"]["split"])


def build_identity(ctx: Context, run_id: str, *, corpus_manifest: str = "corpus/corpus_manifest.json") -> dict[str, Any]:
    ctx.load_sealed(corpus_manifest)
    documents = training_documents(ctx)
    arms: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for definition in arm_definitions(ctx):
        adapter = load_adapter(ctx, definition)
        try:
            with adapter:
                adapter.fit(documents)
                identity = adapter.describe()
                identity["identity_sha256"] = sha256_json(identity)
                arms.append(identity)
        except Exception as exc:  # noqa: BLE001 - recorded, never suppressed
            failures.append(
                {
                    "arm_id": definition["arm_id"],
                    "role": definition["role"],
                    "required": bool(definition.get("required")),
                    "artifact": definition["artifact"],
                    "error": failure_details(exc),
                }
            )

    loaded = {arm["arm_id"] for arm in arms}
    required = [definition["arm_id"] for definition in arm_definitions(ctx) if definition.get("required")]
    missing_required = [arm_id for arm_id in required if arm_id not in loaded]
    overall = sha256_json({arm["arm_id"]: arm["identity_sha256"] for arm in arms})

    payload = {
        "schema": "tbaf.tokenizer_identity.v1",
        "status": "COMPLETE" if not missing_required and not failures else "PARTIAL",
        "arms": arms,
        "failures": failures,
        "required_arms": required,
        "missing_required_arms": missing_required,
        "loaded_arm_count": len(arms),
        "overall_identity_sha256": overall,
        "fit_protocol": {
            "split": ctx.config["fitting"]["split"],
            "method": ctx.config["fitting"]["method"],
            "document_words": ctx.config["fitting"]["document_words"],
            "document_count": len(documents),
            "documents_sha256": sha256_json(documents),
            "total_words": sum(len(document.split()) for document in documents),
        },
        "prerequisite": {
            "corpus_manifest": corpus_manifest,
            "corpus_manifest_sha256": sha256_file(ctx.evidence_root / corpus_manifest),
        },
        "policy": [
            "Each identity is loaded from its declared artifact and hash-verified.",
            "A failed load or hash mismatch is recorded as a failure, never replaced by another tokenizer.",
            "Published, candidate and reference identities are never merged.",
        ],
    }
    inputs = {
        "corpus_manifest": input_record(corpus_manifest, sha256_file(ctx.evidence_root / corpus_manifest)),
        "config": input_record("configs/tbaf_config.json", sha256_file(ctx.project_root / "configs" / "tbaf_config.json")),
    }
    return seal(
        payload,
        run_id=run_id,
        config_sha256=ctx.config_sha256,
        code_sha256=ctx.code_sha256,
        inputs=inputs,
    )

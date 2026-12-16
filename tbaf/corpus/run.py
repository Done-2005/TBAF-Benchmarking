"""Corpus manifest evidence generation."""
from __future__ import annotations

from typing import Any

from tbaf_common.context import Context
from tbaf_common.documents import corpus_file_hashes
from tbaf_common.hashing import sha256_file
from tbaf_common.integrity import input_record, seal
from tbaf_common.jsonio import write_json
from corpus.manifest import build_corpus_manifest


def run(ctx: Context, run_id: str) -> dict[str, Any]:
    manifest = build_corpus_manifest(ctx)
    corpus_hashes = corpus_file_hashes(ctx)
    manifest["source_file_hashes"] = corpus_hashes
    sealed = seal(
        manifest,
        run_id=run_id,
        config_sha256=ctx.config_sha256,
        code_sha256=ctx.code_sha256,
        inputs={
            "config": input_record(
                "configs/tbaf_config.json",
                sha256_file(ctx.project_root / "configs" / "tbaf_config.json"),
            ),
            **{
                f"corpus/{split}": input_record(
                    f"{ctx.config['corpus']['root']}/{filename}", digest
                )
                for split, digest in corpus_hashes.items()
                for filename in [ctx.config["corpus"]["splits"][split]]
            },
        },
    )
    write_json(ctx.evidence_path("corpus", "corpus_manifest.json"), sealed)
    return sealed

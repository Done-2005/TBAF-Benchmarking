"""Document construction shared by fitting, metrics and performance runs.

Documents are fixed-size word windows. This makes per-document encode/decode
latency and exact round-trip comparisons well defined and identical across
tokenizers.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .context import Context


def split_text(ctx: Context, split: str) -> str:
    corpus = ctx.config["corpus"]
    filename = corpus["splits"][split]
    path = ctx.project_path(corpus["root"]) / filename
    return path.read_text(encoding="utf-8")


def word_windows(text: str, size: int) -> list[str]:
    if size < 1:
        raise ValueError("document size must be positive")
    words = text.split()
    return [" ".join(words[index : index + size]) for index in range(0, len(words), size)]


def documents_for_split(ctx: Context, split: str, *, size: int | None = None) -> list[str]:
    document_words = int(size if size is not None else ctx.config["fitting"]["document_words"])
    documents = word_windows(split_text(ctx, split), document_words)
    limit = ctx.config["intrinsic"].get("max_documents_per_split")
    if limit is not None:
        documents = documents[: int(limit)]
    return documents


def all_documents(ctx: Context, *, size: int | None = None) -> dict[str, list[str]]:
    return {
        split: documents_for_split(ctx, split, size=size)
        for split in ctx.config["intrinsic"]["splits"]
    }


def corpus_file_hashes(ctx: Context) -> dict[str, str]:
    from .hashing import sha256_file

    corpus = ctx.config["corpus"]
    root = ctx.project_path(corpus["root"])
    return {
        split: sha256_file(Path(root) / filename)
        for split, filename in corpus["splits"].items()
    }

"""Corpus module: manifest, provenance, splits, domain labels and statistics."""
from __future__ import annotations

from .manifest import build_corpus_manifest, corpus_statistics

__all__ = ["build_corpus_manifest", "corpus_statistics"]

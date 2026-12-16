"""Tokenizer adapter contract.

An adapter is an explicit, fingerprinted implementation of one tokenizer
identity. It never falls back to a different tokenizer and never claims a
capability it does not have. Operations outside the declared contract raise
``UnsupportedOperation`` and are reported as NOT SUPPORTED.
"""
from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Sequence

from tbaf_common.context import Context
from tbaf_common.errors import UnsupportedOperation
from tbaf_common.hashing import sha256_json


def vocab_fingerprint(vocab: dict[str, int]) -> str:
    return sha256_json({str(key): int(value) for key, value in sorted(vocab.items())})


class TokenizerAdapter(ABC):
    adapter_kind = "abstract"

    def __init__(self, definition: dict[str, Any], ctx: Context) -> None:
        self.definition = definition
        self.ctx = ctx
        self.arm_id = str(definition["arm_id"])
        self.warnings: list[str] = []

    # ------------------------------------------------------------------ lifecycle
    def load(self) -> "TokenizerAdapter":
        return self

    def close(self) -> None:
        return None

    def __enter__(self) -> "TokenizerAdapter":
        return self.load()

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False

    # ------------------------------------------------------------------ fitting
    @abstractmethod
    def fit(self, documents: Sequence[str]) -> None:
        raise NotImplementedError

    # ------------------------------------------------------------------ core ops
    @abstractmethod
    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    @abstractmethod
    def decode(self, ids: Sequence[int]) -> str:
        raise NotImplementedError

    @abstractmethod
    def vocab(self) -> dict[str, int]:
        raise NotImplementedError

    def vocab_size(self) -> int:
        return len(self.vocab())

    def token_string(self, token_id: int) -> str:
        inverse = {value: key for key, value in self.vocab().items()}
        return inverse[token_id]

    def decode_units(self, ids: Sequence[int]) -> list[str]:
        return [self.token_string(int(token_id)) for token_id in ids]

    def surface_text(self, ids: Sequence[int]) -> str:
        """Text-like reconstruction used for derived character metrics."""
        return self.decode(ids)

    # ------------------------------------------------------------------ contract
    @abstractmethod
    def special_ids(self) -> set[int]:
        raise NotImplementedError

    def unknown_id(self) -> int | None:
        return None

    def supports(self, operation: str) -> bool:
        return operation in {"encode", "decode", "vocab"}

    def require(self, operation: str) -> None:
        if not self.supports(operation):
            raise UnsupportedOperation(f"{self.arm_id}: operation {operation!r} is not supported by this tokenizer")

    def word_form_support(self) -> set[str] | None:
        return None

    def word_form_support_note(self) -> str:
        return "no closed word-form vocabulary; word forms are compositional"

    def declared_round_trip(self) -> dict[str, Any]:
        return {
            "contract": "exact_source_text",
            "status": "MEASURED",
            "description": "decode(encode(text)) must reproduce the source text exactly",
        }

    def round_trip(self, text: str) -> dict[str, Any]:
        observed = self.decode(self.encode(text))
        return {
            "status": "MEASURED",
            "contract": "exact_source_text",
            "expected": text,
            "observed": observed,
            "exact": observed == text,
        }

    def native_oov_report(self, text: str) -> dict[str, Any] | None:
        return None

    # ------------------------------------------------------------------ state
    def save_state(self, path: str | Path) -> None:
        raise UnsupportedOperation(f"{self.arm_id}: save_state is not supported")

    def load_state(self, path: str | Path) -> None:
        raise UnsupportedOperation(f"{self.arm_id}: load_state is not supported")

    # ------------------------------------------------------------------ identity
    def describe(self) -> dict[str, Any]:
        raise NotImplementedError

    def vocab_composition(self) -> dict[str, Any]:
        return {
            "total": self.vocab_size(),
            "categories": {"tokens": self.vocab_size()},
            "method": "adapter-specific",
        }

    def state_hash(self) -> str:
        return vocab_fingerprint(self.vocab())

    def artifact_hash(self) -> str:
        return str(self.definition["artifact_sha256"])

    def base_identity(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "role": self.definition["role"],
            "adapter": self.adapter_kind,
            "package": self.definition.get("package"),
            "version": self.definition.get("version"),
            "identity_status": self.definition.get("identity_status"),
            "required": bool(self.definition.get("required")),
            "artifact": {
                "path": self.definition["artifact"],
                "expected_sha256": self.definition["artifact_sha256"],
                "actual_sha256": self.artifact_hash(),
                "hash_status": ("MATCH" if self.artifact_hash() == self.definition["artifact_sha256"] else "MISMATCH"),
            },
            "vocab_size": self.vocab_size(),
            "vocab_sha256": self.state_hash(),
            "vocab_composition": self.vocab_composition(),
            "special_ids": sorted(self.special_ids()),
            "unknown_id": self.unknown_id(),
            "declared_round_trip": self.declared_round_trip(),
            "word_form_support_note": self.word_form_support_note(),
            "fit": {
                "split": self.ctx.config["fitting"]["split"],
                "method": self.ctx.config["fitting"]["method"],
            },
            "notes": list(self.definition.get("notes", [])),
            "warnings": list(self.warnings),
        }


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

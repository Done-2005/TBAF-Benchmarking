"""Adapters for local reference tokenizers (byte-BPE and character level).

Reference implementations are vendored under ``tokenizer_adapters/`` and
hash-pinned in the config. They are benchmark references, not products.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Sequence

from tbaf_common.errors import HashMismatchError
from tbaf_common.hashing import sha256_file
from tokenizer_adapters.base import TokenizerAdapter


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ByteBpeAdapter(TokenizerAdapter):
    adapter_kind = "bpe_local"

    def __init__(self, definition: dict[str, Any], ctx) -> None:
        super().__init__(definition, ctx)
        self._path = ctx.project_path(definition["artifact"])
        self._module: Any = None
        self._tokenizer: Any = None
        self.target_vocab_size = int(definition.get("target_vocab_size", 2048))

    def load(self) -> "ByteBpeAdapter":
        actual = sha256_file(self._path)
        expected = self.definition["artifact_sha256"]
        if actual != expected:
            raise HashMismatchError(f"reference BPE hash mismatch: expected {expected}, got {actual}")
        self._module = _load_module(self._path, "tbaf_vendor_bpe")
        self._tokenizer = self._module.ByteBpeTokenizer(self.target_vocab_size)
        return self

    def fit(self, documents: Sequence[str]) -> None:
        self._tokenizer.fit(list(documents))

    def encode(self, text: str) -> list[int]:
        return [int(value) for value in self._tokenizer.encode(text)]

    def decode(self, ids: Sequence[int]) -> str:
        return str(self._tokenizer.decode(list(ids)))

    def vocab(self) -> dict[str, int]:
        return {str(key): int(value) for key, value in self._tokenizer.vocab.items()}

    def token_string(self, token_id: int) -> str:
        return str(self._tokenizer.id_to_label[int(token_id)])

    def special_ids(self) -> set[int]:
        return {int(self._tokenizer.pad_id), int(self._tokenizer.eos_id)}

    def unknown_id(self) -> int | None:
        return int(self._tokenizer.unk_id)

    def supports(self, operation: str) -> bool:
        return operation in {"encode", "decode", "vocab", "save", "load", "byte_fallback"}

    def save_state(self, path: str | Path) -> None:
        self._tokenizer.save(path)

    def load_state(self, path: str | Path) -> None:
        self._tokenizer = type(self._tokenizer).load(path)

    def declared_round_trip(self) -> dict[str, Any]:
        return {
            "contract": "exact_source_text",
            "status": "MEASURED",
            "description": "byte-level tokenizer; decode(encode(text)) must reproduce valid UTF-8 source text exactly",
        }

    def word_form_support(self) -> set[str] | None:
        return None

    def word_form_support_note(self) -> str:
        return "byte-level tokenizer; any valid UTF-8 word form is representable by construction"

    def vocab_composition(self) -> dict[str, Any]:
        vocabulary = self.vocab()
        byte_labels = {f"<0x{value:02X}>" for value in range(256)}
        byte_tokens = sum(1 for label in vocabulary if label in byte_labels)
        special = sum(1 for label in vocabulary if label in {"<pad>", "<unk>", "<eos>"})
        return {
            "total": len(vocabulary),
            "categories": {
                "special": special,
                "byte": byte_tokens,
                "merge": len(vocabulary) - special - byte_tokens,
            },
            "merges": len(self._tokenizer.merges),
            "target_vocab_size": self.target_vocab_size,
            "method": "exact base-byte labels plus special labels",
        }

    def describe(self) -> dict[str, Any]:
        identity = self.base_identity()
        identity.update(
            {
                "module_version": getattr(self._module, "VERSION", None),
                "target_vocab_size": self.target_vocab_size,
                "merge_count": len(self._tokenizer.merges),
                "capabilities": {
                    operation: self.supports(operation)
                    for operation in ("encode", "decode", "vocab", "save", "load", "byte_fallback", "oov_report")
                },
                "contract_sha256": str(self._tokenizer.fingerprint()),
                "provenance": "vendored byte-for-byte from TOKENIZER_PAPER_BENCH_001/scripts/bpe_tokenizer.py",
            }
        )
        return identity


class CharAdapter(TokenizerAdapter):
    adapter_kind = "char_local"

    def __init__(self, definition: dict[str, Any], ctx) -> None:
        super().__init__(definition, ctx)
        self._path = ctx.project_path(definition["artifact"])
        self._module: Any = None
        self._tokenizer: Any = None

    def load(self) -> "CharAdapter":
        actual = sha256_file(self._path)
        expected = self.definition["artifact_sha256"]
        if actual != expected:
            raise HashMismatchError(f"reference char hash mismatch: expected {expected}, got {actual}")
        self._module = _load_module(self._path, "tbaf_reference_char")
        self._tokenizer = self._module.CharTokenizer()
        return self

    def fit(self, documents: Sequence[str]) -> None:
        self._tokenizer.fit(list(documents))

    def encode(self, text: str) -> list[int]:
        return [int(value) for value in self._tokenizer.encode(text)]

    def decode(self, ids: Sequence[int]) -> str:
        return str(self._tokenizer.decode(list(ids)))

    def vocab(self) -> dict[str, int]:
        return {str(key): int(value) for key, value in self._tokenizer.vocab.items()}

    def token_string(self, token_id: int) -> str:
        return str(self._tokenizer.id_to_char[int(token_id)])

    def special_ids(self) -> set[int]:
        return {int(self._tokenizer.pad_id), int(self._tokenizer.eos_id)}

    def unknown_id(self) -> int | None:
        return int(self._tokenizer.unk_id)

    def supports(self, operation: str) -> bool:
        return operation in {"encode", "decode", "vocab", "save", "load"}

    def save_state(self, path: str | Path) -> None:
        self._tokenizer.save(path)

    def load_state(self, path: str | Path) -> None:
        self._tokenizer = type(self._tokenizer).load(path)

    def declared_round_trip(self) -> dict[str, Any]:
        return {
            "contract": "exact_source_text_if_all_characters_seen",
            "status": "MEASURED",
            "description": (
                "decode(encode(text)) is exact when every character occurred during fitting; unseen "
                "characters become UNK and decode as U+FFFD, so lossy cases are visible."
            ),
        }

    def round_trip(self, text: str) -> dict[str, Any]:
        observed = self.decode(self.encode(text))
        return {
            "status": "MEASURED",
            "contract": "exact_source_text_if_all_characters_seen",
            "expected": text,
            "observed": observed,
            "exact": observed == text,
            "unseen_characters": sorted({character for character in text if character not in self.vocab()}),
        }

    def word_form_support(self) -> set[str] | None:
        return None

    def word_form_support_note(self) -> str:
        return "character vocabulary; word forms are compositional, not stored as lexical atoms"

    def vocab_composition(self) -> dict[str, Any]:
        vocabulary = self.vocab()
        special = sum(1 for symbol in vocabulary if symbol in {"<pad>", "<unk>", "<eos>"})
        return {
            "total": len(vocabulary),
            "categories": {
                "special": special,
                "character": len(vocabulary) - special,
            },
            "method": "character vocabulary symbol class",
        }

    def describe(self) -> dict[str, Any]:
        identity = self.base_identity()
        identity.update(
            {
                "module_version": getattr(self._module, "VERSION", None),
                "capabilities": {
                    operation: self.supports(operation)
                    for operation in ("encode", "decode", "vocab", "save", "load", "oov_report")
                },
                "contract_sha256": str(self._tokenizer.fingerprint()),
            }
        )
        return identity

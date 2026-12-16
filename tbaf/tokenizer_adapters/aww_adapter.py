"""AWW experimental-candidate wheel adapter.

The candidate is explicitly non-canonical. Its declared contract is an
NFC-normalised, whitespace-delimited atomic whole-word tokenizer with an
explicit UNK policy and no byte fallback and no BPE merges.
"""
from __future__ import annotations

import unicodedata
from pathlib import Path
from typing import Any, Sequence

from tbaf_common.hashing import sha256_json
from tokenizer_adapters.base import TokenizerAdapter
from tokenizer_adapters.wheel import WheelEnvironment


class AWWWheelAdapter(TokenizerAdapter):
    adapter_kind = "aww_wheel"

    def __init__(self, definition: dict[str, Any], ctx) -> None:
        super().__init__(definition, ctx)
        self._env = WheelEnvironment(
            ctx.artifact_path(definition["artifact"]),
            package="nrtf_aww",
            expected_sha256=definition["artifact_sha256"],
        )
        self._module: Any = None
        self._tokenizer: Any = None
        self._loaded = False
        self.config: dict[str, Any] = dict(definition.get("config", {}))
        self.version: str | None = None

    def load(self) -> "AWWWheelAdapter":
        self._module = self._env.__enter__()
        self._loaded = True
        self.version = str(getattr(self._module, "__version__", "UNKNOWN"))
        config = self._module.AwwConfig(**self.config)
        config.assert_supported()
        self._tokenizer = self._module.AwwTokenizer(config)
        return self

    def close(self) -> None:
        self._tokenizer = None
        self._module = None
        if self._loaded:
            self._env.__exit__(None, None, None)
            self._loaded = False

    def fit(self, documents: Sequence[str]) -> None:
        self._tokenizer.fit(list(documents))

    def encode(self, text: str) -> list[int]:
        return [int(value) for value in self._tokenizer.encode(text)]

    def decode(self, ids: Sequence[int]) -> str:
        return str(self._tokenizer.decode(list(ids)))

    def vocab(self) -> dict[str, int]:
        return {str(key): int(value) for key, value in self._tokenizer._vocab.items()}

    def special_ids(self) -> set[int]:
        vocabulary = self.vocab()
        return {vocabulary[name] for name in ("<pad>", "<eos>") if name in vocabulary}

    def unknown_id(self) -> int | None:
        return self.vocab().get("<unk>")

    def supports(self, operation: str) -> bool:
        return operation in {"encode", "decode", "vocab", "save", "load", "whole_word_decode"}

    def save_state(self, path: str | Path) -> None:
        self._tokenizer.save(path)

    def load_state(self, path: str | Path) -> None:
        self._tokenizer = type(self._tokenizer).load(path)

    def declared_round_trip(self) -> dict[str, Any]:
        return {
            "contract": "nfc_whitespace_normalized_text",
            "status": "MEASURED",
            "description": (
                "decode(encode(text)) is expected to equal NFC(text) with whitespace-delimited "
                "tokens joined by single spaces. It is not expected to preserve original "
                "whitespace, and unknown words become '<unk>'."
            ),
        }

    @staticmethod
    def _expected(text: str) -> str:
        return " ".join(unicodedata.normalize("NFC", text).split())

    def round_trip(self, text: str) -> dict[str, Any]:
        observed = self.decode(self.encode(text))
        expected = self._expected(text)
        return {
            "status": "MEASURED",
            "contract": "nfc_whitespace_normalized_text",
            "expected": expected,
            "observed": observed,
            "exact": observed == expected,
            "note": "equality is against the NFC/whitespace-normalised form, not the raw input",
        }

    def word_form_support(self) -> set[str] | None:
        return {symbol for symbol in self.vocab() if not symbol.startswith("<")}

    def word_form_support_note(self) -> str:
        return "unique NFC whole-word atoms observed during fitting; closed vocabulary"

    def vocab_composition(self) -> dict[str, Any]:
        vocabulary = self.vocab()
        specials = sum(1 for symbol in vocabulary if symbol.startswith("<"))
        return {
            "total": len(vocabulary),
            "categories": {
                "special": specials,
                "whole_word_atom": len(vocabulary) - specials,
            },
            "method": "AWW vocabulary symbol class",
        }

    def tokenizer_member_hashes(self) -> dict[str, str]:
        return {
            name: digest
            for name, digest in self._env.member_hashes().items()
            if name.startswith("nrtf_aww/") and name.endswith(".py")
        }

    def describe(self) -> dict[str, Any]:
        identity = self.base_identity()
        members = self._env.member_hashes()
        identity.update(
            {
                "module_version": self.version,
                "config": self.config,
                "config_sha256": sha256_json(self.config),
                "capabilities": {
                    operation: self.supports(operation)
                    for operation in ("encode", "decode", "vocab", "save", "load", "whole_word_decode", "oov_report")
                },
                "wheel": {
                    "path": str(self._env.wheel_path),
                    "sha256": self._env.expected_sha256,
                    "members_sha256": members,
                },
                "contract_sha256": sha256_json(
                    {
                        "config": self.config,
                        "vocab_sha256": self.state_hash(),
                        "special_ids": sorted(self.special_ids()),
                        "unknown_id": self.unknown_id(),
                    }
                ),
            }
        )
        return identity

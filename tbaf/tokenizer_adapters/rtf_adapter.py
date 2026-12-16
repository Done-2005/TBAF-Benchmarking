"""RTF wheel adapter.

One adapter instance corresponds to exactly one wheel and one tokenizer kind.
Loading is hash-verified, isolated and explicit; a missing wheel or hash
mismatch is a hard failure, never a fallback.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from tbaf_common.hashing import sha256_json
from tokenizer_adapters.base import TokenizerAdapter
from tokenizer_adapters.wheel import WheelEnvironment


class RTFWheelAdapter(TokenizerAdapter):
    adapter_kind = "rtf_wheel"

    def __init__(self, definition: dict[str, Any], ctx) -> None:
        super().__init__(definition, ctx)
        self._env = WheelEnvironment(
            ctx.artifact_path(definition["artifact"]),
            package="rtf",
            expected_sha256=definition["artifact_sha256"],
        )
        self._module: Any = None
        self._tokenizer: Any = None
        self._loaded = False
        self.version: str | None = None
        self.tokenizer_kind = str(definition.get("tokenizer_kind", "atoms"))

    def load(self) -> "RTFWheelAdapter":
        self._module = self._env.__enter__()
        self._loaded = True
        self.version = str(getattr(self._module, "__version__", "UNKNOWN"))
        self._tokenizer = self._module.RTFTokenizer(kind=self.tokenizer_kind)
        return self

    def close(self) -> None:
        self._tokenizer = None
        self._module = None
        if self._loaded:
            self._env.__exit__(None, None, None)
            self._loaded = False

    def fit(self, documents: Sequence[str]) -> None:
        self._tokenizer.fit_texts(list(documents))

    def encode(self, text: str) -> list[int]:
        return [int(value) for value in self._tokenizer.encode_text(text)]

    def decode(self, ids: Sequence[int]) -> str:
        return " ".join(str(value) for value in self._tokenizer.decode(list(ids)))

    def decode_units(self, ids: Sequence[int]) -> list[str]:
        return [str(value) for value in self._tokenizer.decode(list(ids))]

    def vocab(self) -> dict[str, int]:
        return {str(key): int(value) for key, value in self._tokenizer.vocab().items()}

    def special_ids(self) -> set[int]:
        vocabulary = self.vocab()
        return {vocabulary[name] for name in ("<pad>", "<eos>") if name in vocabulary}

    def unknown_id(self) -> int | None:
        return self.vocab().get("<unk>")

    def supports(self, operation: str) -> bool:
        base = {"encode", "decode", "vocab", "save", "load", "atom_decode"}
        if operation == "oov_report":
            return hasattr(self._tokenizer, "encode_text_report")
        return operation in base

    def save_state(self, path: str | Path) -> None:
        self._tokenizer.save(path)

    def load_state(self, path: str | Path) -> None:
        self._tokenizer = type(self._tokenizer).load(path)

    def declared_round_trip(self) -> dict[str, Any]:
        return {
            "contract": "structured_atom_decode",
            "status": "NOT SUPPORTED",
            "description": (
                "decode(encode(text)) returns RTF atom symbols (for example 'V:word'), not the "
                "source text. Source-text round-trip is not a declared RTF capability."
            ),
        }

    def round_trip(self, text: str) -> dict[str, Any]:
        ids = self.encode(text)
        units = self.decode_units(ids)
        return {
            "status": "NOT SUPPORTED",
            "contract": "structured_atom_decode",
            "expected": None,
            "observed": None,
            "exact": None,
            "observed_atom_count": len(units),
            "observed_atoms_sample": units[:12],
            "reason": "tokenizer decodes to atom symbols; source-text round-trip is not a declared capability",
        }

    def surface_text(self, ids: Sequence[int]) -> str:
        """Derived value-only reconstruction (not the declared contract).

        Structural atoms (``T:``/``R:``) are omitted; ``V:``/``N:`` payloads are
        joined. Unknown IDs decode to ``<unk>``. This is explicitly a derived
        diagnostic used for character metrics, never a round-trip claim.
        """
        units = self.decode_units(ids)
        payload: list[str] = []
        for unit in units:
            if unit == "<unk>":
                payload.append("<unk>")
            elif unit.startswith(("V:", "N:")):
                payload.append(unit[2:])
        return " ".join(payload)

    def word_form_support(self) -> set[str] | None:
        return None

    def word_form_support_note(self) -> str:
        return (
            "RTF vocabulary holds typed atom values (V:/N:), not whole-word source forms; "
            "source-word OOV is not defined for this tokenizer"
        )

    def vocab_composition(self) -> dict[str, Any]:
        categories = {"special": 0, "type_tag": 0, "row_role_tag": 0, "value": 0, "numeric": 0, "other": 0}
        by_prefix: dict[str, int] = {}
        for symbol in self.vocab():
            if symbol in {"<pad>", "<unk>", "<eos>"}:
                categories["special"] += 1
            elif symbol.startswith("T:"):
                categories["type_tag"] += 1
            elif symbol.startswith("R:"):
                categories["row_role_tag"] += 1
            elif symbol.startswith("V:"):
                categories["value"] += 1
            elif symbol.startswith("N:"):
                categories["numeric"] += 1
            else:
                categories["other"] += 1
            prefix = symbol.split(":", 1)[0] if ":" in symbol else symbol
            by_prefix[prefix] = by_prefix.get(prefix, 0) + 1
        return {
            "total": self.vocab_size(),
            "categories": categories,
            "by_prefix": dict(sorted(by_prefix.items())),
            "method": "RTF atom symbol prefix",
        }

    def native_oov_report(self, text: str) -> dict[str, Any] | None:
        if not hasattr(self._tokenizer, "encode_text_report"):
            return None
        report = self._tokenizer.encode_text_report(text)
        return {
            key: value
            for key, value in dict(report).items()
            if key != "ids"
        }

    def tokenizer_member_hashes(self) -> dict[str, str]:
        members = self._env.member_hashes()
        return {
            name: digest
            for name, digest in members.items()
            if name.startswith("rtf/") and name.endswith(".py")
        }

    def describe(self) -> dict[str, Any]:
        identity = self.base_identity()
        identity.update(
            {
                "module_version": self.version,
                "tokenizer_kind": self.tokenizer_kind,
                "capabilities": {
                    operation: self.supports(operation)
                    for operation in ("encode", "decode", "vocab", "save", "load", "atom_decode", "oov_report")
                },
                "wheel": {
                    "path": str(self._env.wheel_path),
                    "sha256": self._env.expected_sha256,
                    "members_sha256": self._env.member_hashes(),
                },
                "contract_sha256": sha256_json(
                    {
                        "tokenizer_kind": self.tokenizer_kind,
                        "vocab_sha256": self.state_hash(),
                        "special_ids": sorted(self.special_ids()),
                        "unknown_id": self.unknown_id(),
                    }
                ),
            }
        )
        return identity

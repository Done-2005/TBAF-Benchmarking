"""Deterministic character-level reference tokenizer.

This is a standard, deliberately simple baseline for TBAF. It is **not** an
RTF/NRTF implementation and makes no product claim.

Contract:
    * Fitted on a declared training split only.
    * One token per Unicode code point that occurred in the fit data.
    * Characters unseen during fitting map to ``<unk>``.
    * ``decode`` renders ``<unk>`` as U+FFFD REPLACEMENT CHARACTER, which is
      recorded so that lossy behaviour is never mistaken for lossless.

The round trip ``decode(encode(text)) == text`` is exact **if and only if**
every character of ``text`` was observed during fitting.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Sequence

VERSION = "1.0.0"
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
EOS_TOKEN = "<eos>"
SPECIALS = (PAD_TOKEN, UNK_TOKEN, EOS_TOKEN)
REPLACEMENT = "\ufffd"


class CharTokenizer:
    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.id_to_char: dict[int, str] = {}
        self._fitted = False

    @property
    def pad_id(self) -> int:
        return self.vocab[PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.vocab[UNK_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.vocab[EOS_TOKEN]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def fit(self, texts: Iterable[str]) -> "CharTokenizer":
        characters = sorted({character for text in texts for character in text})
        self.vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1, EOS_TOKEN: 2}
        for index, character in enumerate(characters, start=len(SPECIALS)):
            self.vocab[character] = index
        self.id_to_char = {value: key for key, value in self.vocab.items()}
        self._fitted = True
        return self

    def encode(self, text: str) -> List[int]:
        if not self._fitted:
            raise ValueError("tokenizer must be fitted before encode()")
        ids = [self.vocab.get(character, self.unk_id) for character in text]
        ids.append(self.eos_id)
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        if not self._fitted:
            raise ValueError("tokenizer must be fitted before decode()")
        chunks: List[str] = []
        for value in ids:
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"invalid token id type: {type(value).__name__}")
            if value not in self.id_to_char:
                raise ValueError(f"invalid token id: {value}")
            if value in (self.pad_id, self.eos_id):
                continue
            if value == self.unk_id:
                chunks.append(REPLACEMENT)
                continue
            chunks.append(self.id_to_char[value])
        return "".join(chunks)

    def fingerprint(self) -> str:
        payload = {
            "version": VERSION,
            "vocab": dict(sorted(self.vocab.items())),
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        import hashlib

        return hashlib.sha256(blob).hexdigest()

    def save(self, path: str | Path) -> None:
        payload = {
            "version": VERSION,
            "specials": list(SPECIALS),
            "characters": [character for character in self.vocab if character not in SPECIALS],
        }
        Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("version") != VERSION:
            raise ValueError("unsupported char snapshot version")
        characters = payload.get("characters")
        if not isinstance(characters, list):
            raise ValueError("char snapshot is missing a character list")
        tokenizer = cls()
        tokenizer.vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1, EOS_TOKEN: 2}
        for index, character in enumerate(sorted(set(characters)), start=len(SPECIALS)):
            tokenizer.vocab[str(character)] = index
        tokenizer.id_to_char = {value: key for key, value in tokenizer.vocab.items()}
        if tokenizer.vocab_size != len(set(tokenizer.vocab.values())):
            raise ValueError("char snapshot vocabulary is not bijective")
        tokenizer._fitted = True
        return tokenizer

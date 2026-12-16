from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

VERSION = "1.0.0"
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
EOS_TOKEN = "<eos>"
SPECIALS = (PAD_TOKEN, UNK_TOKEN, EOS_TOKEN)


class ByteBpeTokenizer:
    """Deterministic byte-level BPE reference tokenizer.

    This is a standard reference implementation for this benchmark only. It is
    not an RTF/NRTF implementation and makes no canonicality claim.
    """

    def __init__(self, target_vocab_size: int = 2048) -> None:
        if target_vocab_size <= 259:
            raise ValueError("target_vocab_size must exceed 256 byte tokens + 3 specials")
        self.target_vocab_size = int(target_vocab_size)
        self.vocab: Dict[str, int] = {}
        self.id_to_label: Dict[int, str] = {}
        self.id_to_bytes: Dict[int, bytes] = {}
        self.merges: Dict[Tuple[int, int], int] = {}
        self.merge_order: List[Tuple[int, int]] = []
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

    def _init_base(self) -> None:
        self.vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1, EOS_TOKEN: 2}
        self.id_to_label = {0: PAD_TOKEN, 1: UNK_TOKEN, 2: EOS_TOKEN}
        self.id_to_bytes = {0: b"", 1: b"", 2: b""}
        for value in range(256):
            token_id = 3 + value
            label = f"<0x{value:02X}>"
            self.vocab[label] = token_id
            self.id_to_label[token_id] = label
            self.id_to_bytes[token_id] = bytes([value])

    def fit(self, texts: Iterable[str]) -> "ByteBpeTokenizer":
        self._init_base()
        corpus = b"\n".join(text.encode("utf-8") for text in texts)
        ids: List[int] = [3 + value for value in corpus]
        pairs = Counter(zip(ids, ids[1:]))
        while len(self.vocab) < self.target_vocab_size and pairs:
            pair = min(pairs, key=lambda item: (-pairs[item], item[0], item[1]))
            if pairs[pair] < 2:
                break
            new_id = len(self.vocab)
            left, right = pair
            label = self.id_to_label[left] + self.id_to_label[right]
            value = self.id_to_bytes[left] + self.id_to_bytes[right]
            self.merges[pair] = new_id
            self.merge_order.append(pair)
            self.vocab[label] = new_id
            self.id_to_label[new_id] = label
            self.id_to_bytes[new_id] = value

            merged: List[int] = []
            index = 0
            while index < len(ids):
                if index + 1 < len(ids) and (ids[index], ids[index + 1]) == pair:
                    merged.append(new_id)
                    index += 2
                else:
                    merged.append(ids[index])
                    index += 1
            ids = merged
            pairs = Counter(zip(ids, ids[1:]))
        self._fitted = True
        return self

    def encode(self, text: str) -> List[int]:
        if not self._fitted:
            raise ValueError("tokenizer must be fitted before encode()")
        ids: List[int] = [3 + value for value in text.encode("utf-8")]
        for pair in self.merge_order:
            merged: List[int] = []
            index = 0
            while index < len(ids):
                if index + 1 < len(ids) and (ids[index], ids[index + 1]) == pair:
                    merged.append(self.merges[pair])
                    index += 2
                else:
                    merged.append(ids[index])
                    index += 1
            ids = merged
        ids.append(self.eos_id)
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        if not self._fitted:
            raise ValueError("tokenizer must be fitted before decode()")
        chunks: List[bytes] = []
        for value in ids:
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"invalid token id type: {type(value).__name__}")
            if value not in self.id_to_bytes:
                raise ValueError(f"invalid token id: {value}")
            if value in (self.pad_id, self.eos_id):
                continue
            if value == self.unk_id:
                chunks.append(b"<unk>")
                continue
            chunks.append(self.id_to_bytes[value])
        return b"".join(chunks).decode("utf-8")

    def fingerprint(self) -> str:
        payload = {
            "version": VERSION,
            "target_vocab_size": self.target_vocab_size,
            "vocab": self.vocab,
            "merges": [[left, right, new_id] for (left, right), new_id in self.merges.items()],
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def save(self, path: str | Path) -> None:
        payload = {
            "version": VERSION,
            "target_vocab_size": self.target_vocab_size,
            "specials": list(SPECIALS),
            "merges": [[left, right, new_id] for (left, right), new_id in self.merges.items()],
        }
        Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ByteBpeTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("version") != VERSION:
            raise ValueError("unsupported BPE snapshot version")
        tokenizer = cls(int(payload["target_vocab_size"]))
        tokenizer._init_base()
        for left, right, new_id in payload["merges"]:
            pair = (int(left), int(right))
            new_id = int(new_id)
            tokenizer.merges[pair] = new_id
            tokenizer.merge_order.append(pair)
            label = tokenizer.id_to_label[pair[0]] + tokenizer.id_to_label[pair[1]]
            value = tokenizer.id_to_bytes[pair[0]] + tokenizer.id_to_bytes[pair[1]]
            tokenizer.vocab[label] = new_id
            tokenizer.id_to_label[new_id] = label
            tokenizer.id_to_bytes[new_id] = value
        tokenizer._fitted = True
        if tokenizer.vocab_size != len(set(tokenizer.vocab.values())):
            raise ValueError("BPE snapshot vocabulary is not bijective")
        return tokenizer

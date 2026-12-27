from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator


CANONICAL_PREFIX = ("<pad>", "<bos>", "<eos>", "<system>", "<user>", "<assistant>", "<tool>", "<receipt>", "<spectral>", "<memory>", "<repository>", "<code>", "<test>", "<execution>", "<nova>", "<mesie>")
CANONICAL_SUFFIX = ("<mathesis>", "<cain>", "<oro>")
CANONICAL_SPECIAL_TOKENS = CANONICAL_PREFIX + CANONICAL_SUFFIX

DEFAULT_SPECIAL_TOKENS = (
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|unk|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|tool|>",
    "<|receipt|>",
    "<|spectral|>",
)


@dataclass(frozen=True)
class TokenizerReport:
    tokenizer_id: str
    vocab_size: int
    merge_count: int
    training_bytes: int
    training_documents: int
    sha256: str

    def to_dict(self) -> dict[str, int | str]:
        return {
            "tokenizer_id": self.tokenizer_id,
            "vocab_size": self.vocab_size,
            "merge_count": self.merge_count,
            "training_bytes": self.training_bytes,
            "training_documents": self.training_documents,
            "sha256": self.sha256,
        }


class AuroBPETokenizer:
    """Repository-native byte BPE tokenizer.

    It starts with a complete byte alphabet, so every UTF-8 string is
    representable, then learns deterministic merges from Medina-owned corpora.
    No external tokenizer service or vocabulary is required.
    """

    def __init__(
        self,
        *,
        tokenizer_id: str = "auro-bpe-v1",
        special_tokens: tuple[str, ...] = DEFAULT_SPECIAL_TOKENS,
        merges: list[tuple[int, int, int]] | None = None,
        token_bytes: dict[int, bytes] | None = None,
    ) -> None:
        self.tokenizer_id = tokenizer_id
        self.special_tokens = tuple(special_tokens)
        self.canonical = self.special_tokens == CANONICAL_SPECIAL_TOKENS
        self.byte_offset = 16 if self.canonical else len(self.special_tokens)
        self.special_to_id = {token: idx for idx, token in enumerate(self.special_tokens)}
        if self.canonical:
            self.special_to_id.update({token: 272 + i for i, token in enumerate(CANONICAL_SUFFIX)})
        self.id_to_special = {idx: token for token, idx in self.special_to_id.items()}
        offset = self.byte_offset
        self.token_bytes = token_bytes or {offset + value: bytes([value]) for value in range(256)}
        self.merges = list(merges or [])
        self.merge_ranks = {(left, right): (rank, new) for rank, (left, right, new) in enumerate(self.merges)}
        self._validate()

    def _validate(self) -> None:
        if len(set(self.special_tokens)) != len(self.special_tokens):
            raise ValueError("special tokens must be unique")
        if not self.canonical and not set(DEFAULT_SPECIAL_TOKENS[:3]).issubset(self.special_tokens):
            raise ValueError("missing required legacy control tokens")
        known = {self.byte_offset + value: bytes([value]) for value in range(256)}
        for token_id, value in known.items():
            if self.token_bytes.get(token_id) != value:
                raise ValueError("immutable byte vocabulary mismatch")
        pairs = set()
        next_id = max(*known, *self.id_to_special) + 1
        for left, right, new in self.merges:
            if left not in known or right not in known or (left, right) in pairs or new != next_id:
                raise ValueError("invalid merge ordering or duplicate pair")
            expected = known[left] + known[right]
            if self.token_bytes.get(new) != expected:
                raise ValueError("merged token bytes do not match its parents")
            known[new] = expected
            pairs.add((left, right))
            next_id += 1
        if self.token_bytes != known or set(known) & self.id_to_special.keys():
            raise ValueError("unexpected vocabulary IDs or control collision")

    @classmethod
    def canonical_v2(cls) -> "AuroBPETokenizer":
        """New checkpoint family: same IDs as the repository release audit."""
        return cls(tokenizer_id="auro-canonical-bpe-v2", special_tokens=CANONICAL_SPECIAL_TOKENS)

    def control_id(self, token: str) -> int:
        """Only trusted callers may add control IDs; encode never interprets text as control."""
        return self.special_to_id[token]

    @property
    def vocab_size(self) -> int:
        return len(self.special_tokens) + len(self.token_bytes)

    @property
    def pad_id(self) -> int:
        return self.special_to_id["<pad>" if self.canonical else "<|pad|>"]

    @property
    def bos_id(self) -> int:
        return self.special_to_id["<bos>" if self.canonical else "<|bos|>"]

    @property
    def eos_id(self) -> int:
        return self.special_to_id["<eos>" if self.canonical else "<|eos|>"]

    def train(
        self,
        texts: Iterable[str],
        *,
        vocab_size: int = 8192,
        min_frequency: int = 2,
        max_training_bytes: int = 64 * 1024 * 1024,
    ) -> TokenizerReport:
        if self.merges:
            raise ValueError("train a fresh tokenizer; existing merge IDs are immutable")
        if min_frequency < 1 or max_training_bytes < 1:
            raise ValueError("training limits must be positive")
        if vocab_size < len(self.special_tokens) + 256:
            raise ValueError("vocab_size is smaller than the lossless byte vocabulary")
        offset = self.byte_offset
        sequences: Counter[tuple[int, ...]] = Counter()
        total_bytes = 0
        documents = 0
        for text in texts:
            raw = text.encode("utf-8")
            if not raw:
                continue
            remaining = max_training_bytes - total_bytes
            if remaining <= 0:
                break
            raw = raw[:remaining]
            if self.canonical:
                # Do not fit partial UTF-8 characters when byte budget is exhausted.
                sample = raw.decode("utf-8", errors="ignore")
                for piece in self._pieces(sample):
                    sequences[tuple(offset + value for value in piece.encode("utf-8"))] += 1
            else:
                sequences[tuple(offset + value for value in raw)] += 1
            total_bytes += len(raw)
            documents += 1

        target_merges = vocab_size - (len(self.special_tokens) + 256)
        next_id = max(*self.token_bytes, *self.id_to_special) + 1
        for _ in range(target_merges):
            counts: Counter[tuple[int, int]] = Counter()
            for sequence, weight in sequences.items():
                for pair in zip(sequence, sequence[1:]):
                    counts[pair] += weight
            if not counts:
                break
            best_pair, frequency = max(
                counts.items(), key=lambda item: (item[1], -item[0][0], -item[0][1])
            )
            if frequency < min_frequency:
                break
            left, right = best_pair
            new_id = next_id
            next_id += 1
            self.token_bytes[new_id] = self.token_bytes[left] + self.token_bytes[right]
            self.merges.append((left, right, new_id))
            updated: Counter[tuple[int, ...]] = Counter()
            for sequence, weight in sequences.items():
                updated[tuple(self._replace_pair(sequence, left, right, new_id))] += weight
            sequences = updated

        self.merge_ranks = {(left, right): (rank, new) for rank, (left, right, new) in enumerate(self.merges)}
        self._validate()
        digest = self.digest()
        return TokenizerReport(
            tokenizer_id=self.tokenizer_id,
            vocab_size=self.vocab_size,
            merge_count=len(self.merges),
            training_bytes=total_bytes,
            training_documents=documents,
            sha256=digest,
        )

    @staticmethod
    def _replace_pair(sequence: list[int], left: int, right: int, new_id: int) -> list[int]:
        output: list[int] = []
        index = 0
        while index < len(sequence):
            if index + 1 < len(sequence) and sequence[index] == left and sequence[index + 1] == right:
                output.append(new_id)
                index += 2
            else:
                output.append(sequence[index])
                index += 1
        return output

    @staticmethod
    def _pieces(text: str) -> Iterator[str]:
        for match in re.finditer(r"\w+|[^\w\s]+|\s+", text):
            piece = match.group()
            for start in range(0, len(piece), 256):
                yield piece[start:start + 256]

    def _encode_piece(self, text: str) -> list[int]:
        sequence = [self.byte_offset + value for value in text.encode("utf-8")]
        while len(sequence) > 1:
            selected = None
            for left, right in zip(sequence, sequence[1:]):
                candidate = self.merge_ranks.get((left, right))
                if candidate is not None and (selected is None or candidate[0] < selected[0]):
                    selected = candidate[0], left, right
            if selected is None:
                break
            _, left, right = selected
            sequence = self._replace_pair(sequence, left, right, self.merge_ranks[(left, right)][1])
        return sequence

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        sequence = [self.bos_id] if add_bos else []
        for piece in (self._pieces(text) if self.canonical else (text,)):
            sequence.extend(self._encode_piece(piece))
        if add_eos:
            sequence.append(self.eos_id)
        return sequence

    def decode(self, token_ids: Iterable[int], *, keep_special: bool = False) -> str:
        chunks: list[bytes] = []
        for token_id in token_ids:
            if token_id in self.id_to_special:
                if keep_special:
                    chunks.append(self.id_to_special[token_id].encode("utf-8"))
            elif token_id in self.token_bytes:
                chunks.append(self.token_bytes[token_id])
            else:
                raise ValueError(f"unknown token ID: {token_id}")
        return b"".join(chunks).decode("utf-8", errors="replace")

    def audit(self, texts: Iterable[str]) -> dict:
        total_bytes = total_tokens = words = identifier_tokens = identifiers = documents = 0
        used: set[int] = set()
        collisions = failures = 0
        import re
        for text in texts:
            tokens = self.encode(text)
            documents += 1
            failures += self.decode(tokens) != text
            collisions += sum(token in self.id_to_special for token in tokens)
            total_bytes += len(text.encode("utf-8"))
            total_tokens += len(tokens)
            words += len(text.split())
            used.update(tokens)
            for identifier in re.findall(r"\b[A-Za-z_][A-Za-z_0-9]*\b", text):
                identifiers += 1
                identifier_tokens += len(self.encode(identifier))
        return {
            "schema": "auro.tokenizer-quality.v2", "tokenizer_sha256": self.digest(),
            "documents": documents, "bytes": total_bytes, "tokens": total_tokens,
            "bytes_per_token": total_bytes / max(total_tokens, 1),
            "tokens_per_word": total_tokens / max(words, 1),
            "tokens_per_identifier": identifier_tokens / max(identifiers, 1),
            "vocabulary_utilization": len(used) / self.vocab_size,
            "round_trip_failures": failures, "control_collisions": collisions,
            "byte_round_trip": documents > 0 and failures == 0,
            "unknown_token": None if self.canonical else "<|unk|>",
            "control_tokens": list(self.special_tokens), "control_token_ids": self.special_to_id,
            "byte_offset": self.byte_offset, "byte_vocab_end_exclusive": self.byte_offset + 256,
            "vocab_size": self.vocab_size,
        }

    def to_dict(self) -> dict:
        return {
            "schema": "auro.foundry.tokenizer.v1",
            "tokenizer_id": self.tokenizer_id,
            "special_tokens": list(self.special_tokens),
            "token_bytes_hex": {str(key): value.hex() for key, value in sorted(self.token_bytes.items())},
            "merges": [list(item) for item in self.merges],
            "vocab_size": self.vocab_size,
        }

    def digest(self) -> str:
        normalized = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(normalized).hexdigest()

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        payload["sha256"] = self.digest()
        target.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "AuroBPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        tokenizer = cls(
            tokenizer_id=payload["tokenizer_id"],
            special_tokens=tuple(payload["special_tokens"]),
            merges=[tuple(int(v) for v in merge) for merge in payload["merges"]],
            token_bytes={int(key): bytes.fromhex(value) for key, value in payload["token_bytes_hex"].items()},
        )
        expected = payload.get("sha256")
        if expected and tokenizer.digest() != expected:
            raise ValueError("tokenizer hash mismatch")
        return tokenizer


def iter_jsonl_text(path: str | Path) -> Iterator[str]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            value = json.loads(line)
            text = value.get("text")
            if isinstance(text, str) and text:
                yield text


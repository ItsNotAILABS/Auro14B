from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterator

import numpy as np

from .tokenizer import AuroBPETokenizer


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _records(path: Path):
    from .corpus import SECRET_PATTERNS
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            text = record.get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            # CorpusBuilder attaches provenance headers; exclude them from dedup identity.
            body = text
            if text.startswith("<|repository:"):
                parts = text.split("\n", 2)
                if len(parts) == 3 and parts[1].startswith("<|path:"):
                    body = parts[2]
            key = hashlib.sha256(body.strip().replace("\r\n", "\n").encode("utf-8")).hexdigest()
            yield key, record, any(pattern.search(text) for pattern in SECRET_PATTERNS)


def split_plan(corpus_path: str | Path, validation_fraction: float = 0.01,
               minimum_validation_records: int = 1, contamination_path: str | Path | None = None):
    """Deterministic document-level holdout, before tokenizer fitting.

    Exact normalized-body hashes are deduped independent of supplied IDs.
    Optional deny-list is JSONL with text, not benchmark names or answer keys.
    """
    if not 0 <= validation_fraction < 1 or minimum_validation_records < 0:
        raise ValueError("invalid validation split")
    path = Path(corpus_path)
    deny = {key for key, _, _ in _records(Path(contamination_path))} if contamination_path else set()
    eligible = set()
    duplicates = secrets = contaminated = 0
    for key, _, unsafe in _records(path):
        if unsafe:
            secrets += 1
        elif key in deny:
            contaminated += 1
        elif key in eligible:
            duplicates += 1
        else:
            eligible.add(key)
    if len(eligible) <= minimum_validation_records:
        raise ValueError("not enough distinct safe documents for disjoint train/validation")
    order = sorted(eligible)
    count = max(minimum_validation_records, round(len(order) * validation_fraction))
    count = min(count, len(order) - 1)
    validation = set(order[:count])
    train = eligible - validation
    manifest = {
        "corpus_sha256": _sha256_file(path), "validation_fraction": validation_fraction,
        "train_records": len(train), "validation_records": len(validation),
        "duplicate_records_dropped": duplicates, "secret_records_dropped": secrets,
        "exact_contamination_records_dropped": contaminated,
        "contamination_reference_sha256": _sha256_file(Path(contamination_path)) if contamination_path else None,
        "near_duplicate_scan": "not-run",
        "split_sha256": hashlib.sha256(json.dumps([sorted(train), sorted(validation)], separators=(",", ":")).encode()).hexdigest(),
    }
    return train, validation, manifest


def iter_split_records(corpus_path: str | Path, keys: set[str]):
    seen = set()
    for key, record, unsafe in _records(Path(corpus_path)):
        if not unsafe and key in keys and key not in seen:
            seen.add(key)
            yield record


def fit_tokenizer(corpus_path: str | Path, output_path: str | Path, *, vocab_size: int = 4096,
                  max_training_bytes: int = 64 * 1024 * 1024,
                  validation_fraction: float = 0.01, contamination_path: str | Path | None = None):
    train_keys, validation_keys, split = split_plan(corpus_path, validation_fraction, 1, contamination_path)
    tokenizer = AuroBPETokenizer.canonical_v2()
    report = tokenizer.train((r["text"] for r in iter_split_records(corpus_path, train_keys)),
                             vocab_size=vocab_size, max_training_bytes=max_training_bytes)
    tokenizer.save(output_path)
    audit = tokenizer.audit(r["text"] for r in iter_split_records(corpus_path, validation_keys))
    audit.update(split)
    if _sha256_file(Path(corpus_path)) != split["corpus_sha256"]:
        raise ValueError("corpus changed while fitting tokenizer")
    if not audit["byte_round_trip"] or audit["control_collisions"]:
        raise ValueError("tokenizer failed independent holdout audit")
    Path(str(output_path) + ".audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True))
    return report, audit


def prepare_token_dataset(
    corpus_path: str | Path,
    tokenizer_path: str | Path,
    output_dir: str | Path,
    *,
    validation_fraction: float = 0.01,
    minimum_validation_records: int = 1,
    contamination_path: str | Path | None = None,
) -> dict:
    """Pack disjoint documents as little-endian uint32, with source token counts."""
    corpus = Path(corpus_path)
    output = Path(output_dir)
    tokenizer = AuroBPETokenizer.load(tokenizer_path)
    train_keys, validation_keys, split = split_plan(corpus, validation_fraction, minimum_validation_records, contamination_path)
    output.mkdir(parents=True, exist_ok=True)
    train_path = output / "train.bin"
    validation_path = output / "validation.bin"
    manifest = {
        "schema": "auro.foundry.token_dataset.v2", "corpus_path": str(corpus.resolve()),
        **split, "tokenizer_path": str(Path(tokenizer_path).resolve()),
        "tokenizer_sha256": tokenizer.digest(), "vocab_size": tokenizer.vocab_size,
        "dtype": "uint32", "endianness": "little",
    }
    for name, keys, path in (("train", train_keys, train_path), ("validation", validation_keys, validation_path)):
        records = tokens = 0
        mixture = {}
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as handle:
            for record in iter_split_records(corpus, keys):
                ids = tokenizer.encode(record["text"], add_bos=True, add_eos=True)
                np.asarray(ids, dtype="<u4").tofile(handle)
                records += 1
                tokens += len(ids)
                domain = str(record.get("domain") or record.get("repository") or "unspecified")
                mixture[domain] = mixture.get(domain, 0) + len(ids)
        temp.replace(path)
        manifest[name] = {"path": str(path.resolve()), "records": records, "tokens": tokens,
                          "sha256": _sha256_file(path), "mixture_tokens": mixture}
    if _sha256_file(corpus) != split["corpus_sha256"]:
        raise ValueError("corpus changed while preparing dataset")
    audit = Path(str(tokenizer_path) + ".audit.json")
    manifest["tokenizer_train_split_verified"] = False
    if audit.exists():
        proof = json.loads(audit.read_text())
        manifest["tokenizer_train_split_verified"] = (
            proof.get("split_sha256") == split["split_sha256"] and
            proof.get("corpus_sha256") == split["corpus_sha256"] and
            proof.get("tokenizer_sha256") == tokenizer.digest()
        )
    manifest["manifest_sha256"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    (output / "dataset-manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def verify_dataset(directory: str | Path, tokenizer_path: str | Path, vocabulary_size: int) -> dict:
    directory = Path(directory)
    manifest = json.loads((directory / "dataset-manifest.json").read_text())
    expected = manifest.pop("manifest_sha256")
    if hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest() != expected:
        raise ValueError("dataset manifest hash mismatch")
    if manifest.get("schema") != "auro.foundry.token_dataset.v2":
        raise ValueError("rebuild legacy dataset: validation may overlap training")
    tokenizer = AuroBPETokenizer.load(tokenizer_path)
    if manifest["tokenizer_sha256"] != tokenizer.digest() or manifest["vocab_size"] != vocabulary_size or tokenizer.vocab_size != vocabulary_size:
        raise ValueError("dataset, model and tokenizer identities differ")
    for name in ("train", "validation"):
        path = directory / f"{name}.bin"
        if _sha256_file(path) != manifest[name]["sha256"] or path.stat().st_size != 4 * manifest[name]["tokens"]:
            raise ValueError(f"{name} dataset hash or size mismatch")
    return manifest | {"manifest_sha256": expected}


class TokenBlockDataset:
    """Map-style dataset over a packed token stream.

    Importing torch is deferred so corpus and tokenizer commands remain usable
    on machines that are not training nodes.
    """

    def __init__(self, path: str | Path, sequence_length: int, *, stride: int | None = None) -> None:
        if sequence_length < 2:
            raise ValueError("sequence_length must be at least 2")
        self.path = Path(path)
        self.sequence_length = int(sequence_length)
        self.stride = int(stride or sequence_length)
        self.tokens = np.memmap(self.path, dtype="<u4", mode="r")
        if len(self.tokens) <= self.sequence_length:
            raise ValueError(f"not enough tokens in {self.path} for sequence length {self.sequence_length}")
        self.blocks = max(1, (len(self.tokens) - self.sequence_length - 1) // self.stride + 1)

    def __len__(self) -> int:
        return self.blocks

    def __getitem__(self, index: int):
        import torch

        if index < 0:
            index += self.blocks
        if not 0 <= index < self.blocks:
            raise IndexError(index)
        start = min(index * self.stride, len(self.tokens) - self.sequence_length - 1)
        chunk = np.asarray(self.tokens[start : start + self.sequence_length + 1], dtype=np.int64)
        return torch.from_numpy(chunk[:-1].copy()), torch.from_numpy(chunk[1:].copy())


def iter_manifest_paths(dataset_dir: str | Path) -> Iterator[Path]:
    manifest = json.loads((Path(dataset_dir) / "dataset-manifest.json").read_text(encoding="utf-8"))
    yield Path(manifest["train"]["path"])
    yield Path(manifest["validation"]["path"])


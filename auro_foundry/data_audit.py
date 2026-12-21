"""Bounded offline corpus quarantine: provenance, exact overlap and near-duplicates.

Operate only on operator-authorized JSONL; never write benchmark text to output.
LSH is candidate generation, not a proof of contamination absence.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

from .dataset import _records, _sha256_file

MASK = (1 << 64) - 1


def _shingles(text: str, width: int) -> set[int]:
    if text.startswith("<|repository:") and text.count("\n") >= 2:
        text = text.split("\n", 2)[2]
    pieces = re.findall(r"\w+|[^\w\s]", text.casefold())
    return {int.from_bytes(hashlib.blake2b("\x1f".join(pieces[i:i+width]).encode(), digest_size=8).digest(), "little")
            for i in range(max(0, len(pieces) - width + 1))}


def _signature(values: set[int]) -> tuple[int, ...]:
    # Independent deterministic affine permutations on an approximately uniform hash.
    return tuple(min(((value ^ ((i+1) * 0x9e3779b97f4a7c15 & MASK)) * 0xd6e8feb86659fd93) & MASK
                     for value in values) for i in range(32))


def curate_corpus(corpus: str | Path, output: str | Path, *, benchmark: str | Path | None = None,
                  similarity: float = .85, overlap_width: int = 13,
                  max_documents: int = 100_000, max_shingles: int = 5_000_000) -> dict:
    """Quarantine suspicious documents; fail closed on memory guard, emit source counts."""
    if not 0 < similarity <= 1 or overlap_width < 5 or min(max_documents, max_shingles) < 1:
        raise ValueError("invalid audit bounds")
    corpus, output = Path(corpus), Path(output)
    if corpus.resolve() == output.resolve():
        raise ValueError("output must be distinct from input")
    denied_hashes, denied_spans = set(), set()
    if benchmark:
        for key, record, _ in _records(Path(benchmark)):
            denied_hashes.add(key)
            denied_spans.update(_shingles(record["text"], overlap_width))
            if len(denied_spans) > max_shingles:
                raise ValueError("benchmark span memory guard exceeded; shard references")
    seen, signatures = set(), {}
    buckets = defaultdict(list)
    counts, domains, reasons = Counter(), Counter(), Counter()
    retained_shingles = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for key, record, unsafe in _records(corpus):
                counts["scanned"] += 1
                if counts["scanned"] > max_documents:
                    raise ValueError("document limit exceeded; shard input")
                reason = None
                if unsafe:
                    reason = "secret_pattern"
                elif key in denied_hashes or (denied_spans and _shingles(record["text"], overlap_width) & denied_spans):
                    reason = "benchmark_exact_or_shared_span"
                elif key in seen:
                    reason = "exact_duplicate"
                values = _shingles(record["text"], 5) if reason is None else set()
                bands = []
                if values:
                    signature = _signature(values)
                    bands = [(i, signature[i:i+4]) for i in range(0, 32, 4)]
                    candidates = {candidate for band in bands for candidate in buckets[band]}
                    for candidate in candidates:
                        other = signatures[candidate]
                        if len(values & other) / len(values | other) >= similarity:
                            reason = "near_duplicate"
                            break
                if reason:
                    reasons[reason] += 1
                    continue
                seen.add(key)
                if values:
                    retained_shingles += len(values)
                    if retained_shingles > max_shingles:
                        raise ValueError("shingle memory guard exceeded; shard input")
                    signatures[key] = values
                    for band in bands:
                        buckets[band].append(key)
                domain = str(record.get("domain") or record.get("repository") or "unspecified")
                domains[domain] += len(record["text"].encode())
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                counts["retained"] += 1
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    receipt = {"schema": "auro.pretraining.curation.v1", "input_sha256": _sha256_file(corpus),
               "output_sha256": _sha256_file(output), "counts": dict(counts), "quarantine_reasons": dict(reasons),
               "domain_bytes": dict(domains), "near_duplicate_jaccard_threshold": similarity,
               "contamination_ngram_width": overlap_width,
               "benchmark_reference_sha256": _sha256_file(Path(benchmark)) if benchmark else None,
               "limitations": ["approximate LSH can miss near-duplicates", "secret patterns are not exhaustive",
                               "license and ownership require operator verification"]}
    Path(str(output) + ".receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--similarity", type=float, default=.85)
    args = parser.parse_args()
    print(json.dumps(curate_corpus(args.corpus, args.output, benchmark=args.benchmark, similarity=args.similarity), indent=2))


if __name__ == "__main__":
    main()

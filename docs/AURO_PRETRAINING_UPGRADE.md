# AURO Foundry pretraining upgrade

This is a review candidate for the native Foundry training lane, not the release of an existing Auro-14B, MESIE or NOVA checkpoint. Existing legacy tokenizer IDs are not migrated. The canonical v2 tokenizer conforms to the separate release audit's control IDs and byte range; it is intended for **new checkpoints** only.

## Reproducible pipeline

Use operator-authorized data. A domain should have a source ID, revision, license/ownership authorization, and an independent benchmark reference when available. Do not ingest benchmark answers into training. Existing corpora and datasets require rebuilding: v1 packed validation could contain copied training tokens.

    python -m auro_foundry.app build-corpus --local-root /authorized/source --output corpus
    python -m auro_foundry.data_audit corpus/corpus.jsonl corpus/curated.jsonl --benchmark /authorized/heldout.jsonl
    python -m auro_foundry.app train-tokenizer --corpus corpus/curated.jsonl --output tokenizer.json --vocab-size 8192 --validation-fraction .05
    python -m auro_foundry.app prepare-dataset --corpus corpus/curated.jsonl --tokenizer tokenizer.json --output dataset --validation-fraction .05
    python -m auro_foundry.app init-config --preset micro --tokenizer tokenizer.json --dataset dataset --steps 200 --accumulation 8 --output train-config.json
    python -m auro_foundry.app train --config train-config.json

Omit the optional benchmark argument only for an explicitly uncertified pilot. The tokenizer fits only train documents and audits holdouts; verify matching manifest and tokenizer digest before training. The curation stage uses approximate LSH and shared 13-token span detection, not exhaustive deduplication or a license audit. Corpus content and paths can contain secrets; pattern filtering is only one defense. Curation reports domain bytes; dataset reports realized token mixture. Intentional target-weighted resampling and distributed sharded corpus processing are not implemented yet.

Train steps are optimizer updates rather than microbatches. Old checkpoint step counters are incompatible with exact resume. New checkpoints bind tokenizer/dataset hashes and world size; same schedule horizon, seed, geometry and same device/backend permit deterministic single-CPU resume. Extending max_steps changes the cosine horizon, so is not bit-exact against the shorter schedule. Mixed precision and distributed paths need GPU/multi-rank certification. FSDP explicitly fails closed rather than pretending DDP is sharding.

## Architecture and scaling

New 500M, 2B, 4.5B, and 8B candidate geometries share the existing GQA/RoPE/SwiGLU/RMSNorm decoder. RoPE is shared across layers; CPU attention fallback is covered by regression tests. Estimates count linear biases correctly. CUDA native GQA is a candidate fast path, not certified on this CPU host. Inference logical retrieval context does not equal dense transformer context.

    python -m auro_foundry.scaling --tokens-per-parameter 20 --sequence 1024 --microbatch 1 --accumulation 16

The 20 tokens/parameter assumption is a planning scenario, not an established optimum for AURO. FLOPs are approximate. State bytes exclude activation, communication, allocator and I/O overhead. Do not instantiate billion-parameter configurations without checking available memory.

## Experiment results and limits

Evidence in evidence/pretraining-upgrade documents the selected public source snapshot at base commit 2f62a635d8296a506458c4d73d783f6eabd38761. The real 180,672-parameter pilot used 14 documents, 11 train and 3 validation. AdamW and Adafactor were compared at identical geometry and 40,960 consumed tokens, using the same external LR schedule. This is a one-seed, unmatched optimizer-hyperparameter comparison. Adafactor may need different settings: do not infer general inferiority. Longer AdamW (320 updates) tested higher token budget and a new schedule horizon.

No official benchmark, broad contamination reference, production GPU, model-family integration certification, browser certification or release promotion occurred. Generated text remained unusable. Use this pass to improve training infrastructure and select subsequent experiments, not to claim model quality.

Next: license-vetted English/Spanish natural text, open-license code, mathematics/science and domain documents; target token mixture and source-balanced shard construction; tokenize on train only; compare 8k/16k/32k vocabularies using held-out compression and loss; fit multi-size compute curves with independently held-out tasks; qualify sharding and multi-GPU resume; only then schedule the 500M and larger runs. Keep official benchmark evaluation separate from training and selection data.

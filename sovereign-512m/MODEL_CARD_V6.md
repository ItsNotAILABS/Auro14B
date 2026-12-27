# AURO Sovereign 512M Continual v6 — research candidate

- 512,024,064 native AURO parameters, grown from the AURO 25.96M lineage; no third-party language-model weights or remote inference.
- Parent SHA256 `eaf9629edc2cde64faa71649940dcb6e8fcc4ce0dafca8ea8af7e94690292e2d`; exact delivered checkpoint SHA256 `61117c286685c87b760e8ea49d1002c91b747ecd5b6baa087f212b65455d27ec`.
- 12 full-parameter CPU Adafactor updates, 6 language replay and 6 multilingual instruction (English, Spanish, French, German, Italian, Portuguese), 909 supervised target positions. The replay pool has 2,713,210 tokens, not all consumed. Six new original training pairs and six distinct validation pairs. FP32 master/BF16 operations/FP16 saved weights with optimizer and RNG.
- Exact checkpoint reload: held-out next-token NLL 3.97336 -> 3.89203; held-out assistant NLL 3.81340 -> 3.42335. Only 576 language positions and 413 assistant positions; authored examples are tiny, not an official benchmark. Six raw independent generated answers remain incoherent or mix languages. Spanish language NLL regressed (5.19486 -> 5.36279); do not promote general quality.
- CPU cached decode: reference FP32 4.84 tokens/s; fused FP32 3.71 tokens/s (slower); fused BF16 14.16 tokens/s with 98.96% top-1 agreement, short 192-position sample, below 99% gate. Reference remains default; BF16 experimental. BF16 halves parameter storage (2.048GB -> 1.024GB), not total runtime memory. Single host/short decode, not universal throughput.
- Native local Studio and isolated hosted-only HTTP chat; no Internet, private memory, financial/trading actions, terminal execution or arbitrary model paths on hosted surface. The underlying Studio's governed tools are separate and are not evidence of language-model intelligence. Host deployment, complete official benchmarks, broad linguistic/finance/coding quality, independent safety audit, mobile performance and production certification remain outstanding.

## Evidence

See `evidence/v6-*` and `evidence/continual-512m-training-receipt.json`. Checkpoint/optimizer artifacts kept in private saved files rather than public Git blobs. Prior versions remain separately identifiable. This research lane is not intended as financial advice, unverified factual authority, or for unattended execution.

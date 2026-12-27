# AURO native inference / showcase — December 26, 2026

Two exact archived checkpoints restored and verified, independent of the existing AURO Studio app. No checkpoint was retrained for this cycle. Neither is human-ready.

## New exact-checkpoint evidence

| Model | Parameters | Finance forced choice | Multilingual forced choice | Reference decode | TTFT (99-token prompt) | Prior held-out language PPL |
|---|---:|---:|---:|---:|---:|---:|
| NOVA-MINI-25M-Recovery-v1 | 25,960,960 | 3/12 | 4/12 | 69.59 tokens/s | 50 ms | 45.57 |
| AURO-Sovereign-512M-Continual-v6 | 512,024,064 | 3/12 | 4/12 | 5.63 tokens/s | 519 ms | 49.01 |

PPL is exp(previous mean language NLL), six languages and 576 target positions from the earlier exact-reload diagnostic. New forced choice diagnostic is independently authored, 24 questions, four options, 25% chance per question, **not an official leaderboard or investment-use evaluation**. This is diagnostic evidence, not a claim of useful general intelligence. Scores do not justify a production release.

Exact checkpoint SHA256:
- NOVAMINI `c6a003a88605693868fd66bd757ee29970961c18d1aba1d296da22088ee1699a`
- 512M `61117c286685c87b760e8ea49d1002c91b747ecd5b6baa087f212b65455d27ec`

Standalone dynamic INT8 improved median decode throughput 2.56× and 5.21× respectively, but failed 99% next-token agreement; do not select it as a standalone response engine. 512M experimental greedy speculative decoding instead uses an INT8 draft, FP32 target verification and rollback of both request-local caches after a mismatch. Six 16-token multilingual probes produced identical reference token sequences; 92% proposal acceptance; measured wall-clock 1.50× speedup including prefill. Numerical chunk parity is empirical, not universal; reference remains default. Opt in on the tested six-thread / FBGEMM setting only after reading the receipt.

```sh
python inference_evidence.py --checkpoint runs/continual-512m-v6/final.pt --output evidence/512m-inference-evidence.json --threads 6
python speculative_cpu.py --checkpoint runs/continual-512m-v6/final.pt --output evidence/512m-speculative-cpu.json --threads 6
# generate AURO_ACCESS_TOKEN independently (>=32 URL-safe chars) and set AURO_PUBLIC_ORIGIN.
AURO_CPU_KERNEL_MODE=speculative-int8-fp32 python hosted_chat.py --checkpoint runs/continual-512m-v6/final.pt --sha256 61117c286685c87b760e8ea49d1002c91b747ecd5b6baa087f212b65455d27ec --threads 6
```

## Hash-verified weight deltas
Both parent archives and child artifacts were recovered and hashed; logical tensors compared in common FP16 representation (tied head excluded). NOVAMINI parent step 24 → child step 60: 25,579,071 / 25,960,960 values changed (98.53%); RMS delta 0.00065387; relative L2 2.086%. AURO pretrain milestone step 8 → continual step 14: 472,312,610 / 512,024,064 changed (92.24%); RMS delta 0.000072973; relative L2 0.5163%. These show real weight changes, not improved ability. See `evidence/novamini-weight-diff.json` and `evidence/512m-weight-diff.json` for full tensor-level receipts.

## Browser launch
The standalone static `native-showcase/` can be hosted on Vercel without running neural inference in a cloud function. It accepts a separate 51,971,668-byte FP16 NOVAMINI artifact; exact digest `6f597b7dd9643cbced6cf8ee7096c05478853d31feb4f7397afcd167f70c8802`. The browser checks the entire artifact against the release manifest before tensor parsing; no upload, PyTorch/pickle, GPU or provider call. FP16 bits are widened to FP32 for computation. Node JS tests compared five tokenizer cases and three full-vocabulary logits/greedy generations against PyTorch; max absolute SIMD logit delta under 0.000009, all three greedy sequences exact. Tampered file rejected. A native WebAssembly SIMD FP32 matvec path, with a pure JS fallback, passed the same three reference probes. Sequential warmed Node comparison: 23.92 to 110.96 decode tokens/s (4.64×), 4.71× prefill speedup, all greedy sequences matched. Actual local Chromium test using SIMD: 144 prompt tokens, 1.64 s first token, 2 generated tokens (including EOS), encrypted-note roundtrip and receipt export passed; the short decode sample is not a robust throughput benchmark. Browser CPU is a different performance target and must be measured per device.

```sh
python export_browser.py --checkpoint runs/novamini-recovery-v1/final.pt --sha256 c6a003a88605693868fd66bd757ee29970961c18d1aba1d296da22088ee1699a --output NOVA-MINI-25M-Recovery-v1.auro --receipt evidence/novamini-browser-export.json
cd native-showcase
npm run build
python -m http.server 8080 --directory dist
```

Select the artifact using the file picker. Model weights are not included in the public repository or the static site; the operator must obtain the exact artifact separately. 512M browser import intentionally disabled: FP32 expansion and memory overhead are unsuitable for many phones; use a persistent authenticated CPU process, preferably 8+ GB RAM for reference and 12+ GB for speculative experimentation. Profile actual target hardware first. No cloud model service is configured. Static showcase deployment is separate from the persistent CPU inference service.

## Memory and evidence
Browser conversation history and user-selected notes remain local. Explicit inclusion adds an untrusted tool/evidence frame; receipt records checkpoint/artifact digest, token counts, question/answer/source hashes and no external tool action. User can encrypt one note with WebCrypto PBKDF2/AES-GCM and save it per browser origin. This is a limited separate browser note vault (not a replacement for the native Nexus vault); no automatic weight learning, no external transmission. Existing Python Vault integration uses scoped retrieval, audit verification and immutable evidence attribution; `vault_inference.py` runs a real checkpoint and returns source excerpts separately from raw, potentially incorrect draft. Do not send credentials into the model. No trading execution granted.

Evidence: `evidence/novamini-inference-evidence.json`, `evidence/512m-inference-evidence.json`, `evidence/512m-speculative-cpu.json`, `evidence/novamini-browser-parity.json`, `evidence/novamini-browser-export.json`, `evidence/novamini-vault-inference.json`.

Next: larger contamination-audited multilingual + finance datasets and substantially longer training; standardized benchmarks; portable mobile tests; verified CPU endpoint and controlled rollout. Release readiness remains blocked by weak model quality and broader certification.

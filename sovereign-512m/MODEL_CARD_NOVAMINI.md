# NOVA-MINI-25M-Recovery-v1

Date: 2026-12-26. This is a **new AURO-derived NOVAMINI research candidate**, not a recovered original July model or a production chatbot. Original 2026 roadmap identity is preserved.

- Exact restored AURO 25,960,960-parameter parent SHA256: `dac125ccdbc061ea1b271a2ecc3318474da42d70be45165014038acf5238bf24`.
- Native CPU full-parameter Adafactor training: 24 language + 12 assistant updates, 5,850 target positions; English, Spanish, French, German, Italian, Portuguese. FP16 checkpoint, FP32 reference inference, 512-token configured context.
- Checkpoint SHA256: `c6a003a88605693868fd66bd757ee29970961c18d1aba1d296da22088ee1699a`.
- Held-out fixed probe, parent to exact FP16 reload: language NLL 3.97353 → 3.81935; assistant NLL 3.81449 → 3.44336, not a comprehension or general benchmark. Spanish language loss worsened. Six raw conversations remain poor; no user-readiness claim.
- Reference 60.4 tokens/s; fused FP32 62.6 tokens/s, BF16 120.2 tokens/s on this CPU, neither optimized mode passed the full speed/parity gate, reference remains default. Speed is a short host-specific sample.
- Actual NOVA checkpoint client received raw native 12-token output with matching checkpoint identity over loopback HTTP. The response was not useful; no remote provider, no cloud deployment.
- Private checkpoint package is separate from source. Do not bundle user data, private research, credential material, or third-party weights in public artifacts.

## Reproduce
From this lane, restore exact parent under `runs/cpu-growth-25m/` with tokenizer and integrity sidecar, plus pinned curriculum and held-out evaluation files. Run:
```sh
python train_novamini.py --pretrain 24 --align 12 --seq 96 --batch 2 --threads 6 --checkpoint-every 12
python verify_512.py --checkpoint runs/novamini-recovery-v1/final.pt --output evidence/novamini-exact-reload.json
python live_smoke.py --checkpoint runs/novamini-recovery-v1/final.pt --output evidence/novamini-live-http.json
```
For the chat catalog, install the checkpoint, tokenizer and SHA sidecar in `runs/novamini-recovery-v1/`. Use the closed local model catalog; no fallback. CPU training does not imply large-scale pretraining. Do not rely on model outputs for financial or consequential decisions.

Evidence: `evidence/novamini-training-receipt.json`, `evidence/novamini-baseline.json`, `evidence/novamini-exact-reload.json`, `evidence/novamini-bridge-http.json`.

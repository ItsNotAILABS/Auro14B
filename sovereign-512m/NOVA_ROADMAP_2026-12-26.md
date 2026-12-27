# ITSNOTAILABS model-family roadmap — 2026-12-26

A July roadmap covered NOVA LLM, lightweight NOVAMINI, and a planned 14B Medina-Native cryptocurrency model within the Sovereign Node OS program. This status separates architecture, executable inference, trained weights, and release readiness.

| Lane | Evidence and status |
|---|---|
| NOVA LLM | Original SDK/model-family engineering recovered; July family harness was not an independently trained neural checkpoint. A local, identity-pinned bridge connects the NOVA SDK to actual native checkpoint inference. |
| NOVAMINI | Original July learned weights not located. New NOVA-MINI-25M-Recovery-v1 derived from exact AURO 25.96M parent: 36 CPU updates, 5,850 target positions, six-language probe. Raw answers not user-ready. |
| AURO Sovereign | 512,024,064 parameters; brief CPU continual training and six-language evaluation; exact reload and loopback native generation. Research alpha, not a fully pretrained foundation model. |
| Medina-Native | 14B crypto-specialist target remains open; an 8B-class governed runtime uses Qwen3-8B upstream foundation weights, not independent Medina-trained 14B weights. |
| Sovereign Node OS / NOVA intelligence | Architecture and governance plane: permissioned execution, private user context and evidence. Runtime integration is distinct from model quality. |

## Public engineering anchors
- [AURO training, model cards, CPU kernel and inference evidence](https://github.com/ItsNotAILABS/Auro14B/pull/105)
- [NOVA SDK](https://github.com/ItsNotAILABS/NOVA-private-root)
- [NOVA Intelligence](https://github.com/ItsNotAILABS/nova-intelligence)

Next: sustained licensed-corpus pretraining, conversation-quality and multilingual held-out evaluation; verify original checkpoint lineage; measure CPU kernels by correctness and speed; publish checksummed artifacts only after rights and quality review. Finance requires deterministic calculations and sourced facts, not reliance on unreliable neural output. Keep user-private learning local and opt-in. No model marks a deployment or action complete without evidence. No public service, 14B release, or production-readiness claim is made.

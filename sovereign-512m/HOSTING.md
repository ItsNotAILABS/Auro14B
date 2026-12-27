# AURO Sovereign 512M — training and hosting

**Status:** CPU research checkpoint; not a production-quality conversational model. This lane is independent of the KILN identity repository and the larger AURO architecture targets. All weights are native to AURO. No remote LLM fallback, no automatic deployment and no external charges in the verification cycle.

## Start locally

1. Obtain the trusted AURO Studio v5 release and the exact original 512M growth checkpoint from your saved files. Install this source lane over the v5 folder. For continued training, restore `runs/cpu-growth-512m/final.pt`, the tokenizer, and SHA-256 sidecar. Restore the inherited replay/validation files from v5. For native v6 inference, restore the v6 checkpoint archive under `runs/continual-512m-v6/` (checkpoint, tokenizer, SHA-256). Never substitute an unverified model file. Weights and inherited datasets are deliberately excluded from public Git history.
2. `./setup.sh` using Python 3.11/3.12. Run `./launch.sh`; select `AURO Sovereign 512M · v6 continual`. This loopback desktop Studio keeps its private memory vault and explicit permission gates.
3. For a minimal isolated browser chat service (does not expose memory, research or financial execution):

```sh
export AURO_ACCESS_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export AURO_PUBLIC_ORIGIN=http://127.0.0.1:7860
export AURO_CHECKPOINT_SHA256="$(cat runs/continual-512m-v6/final.pt.sha256)"
.venv/bin/python hosted_chat.py --checkpoint runs/continual-512m-v6/final.pt --sha256 "$AURO_CHECKPOINT_SHA256" --port 7860 --threads 6
```

Open http://127.0.0.1:7860 and enter the token from your own terminal. Token stays in page memory; conversation never persists server-side. Model status is derived from the actual loaded checkpoint. One inference at a time; requests have strict limits. Responses are raw experimental text. Do not give the service private records unless you control its host. No tools or private data are exposed by the hosted chat.

## CPU Docker deployment

```sh
docker build -t auro-sovereign-512m .
# Provide the exact HTTPS origin of your reverse proxy.
export AURO_PUBLIC_ORIGIN=https://your-existing-host.example
# Set AURO_ACCESS_TOKEN via your private environment (not Git).
docker run --rm --read-only --tmpfs /tmp -p 127.0.0.1:7860:7860 \
  -e AURO_ACCESS_TOKEN -e AURO_PUBLIC_ORIGIN -e AURO_CHECKPOINT_SHA256 \
  -e AURO_THREADS=4 -v "$PWD/runs/continual-512m-v6:/weights:ro" auro-sovereign-512m
```

Terminate TLS at a trusted reverse proxy; set the exact external origin. The public endpoint never switches models or downloads arbitrary files. Mount trusted weights on persistent storage. Start with 8 GB RAM or more for reference FP32 inference (host overhead varies); 16 GB preferable for training. Do not expose the server directly over unencrypted Internet. Set platform request timeouts and spending limits. Container and cloud deployment must be verified on the destination host, not assumed from local HTTP tests.

Hosting choices: existing machine/private server for zero *new* hosting spend; CPU VM or Railway container with a volume (usage billed); Hugging Face Docker Space with persistent/private weights if account's compute entitlement permits (CPU Basic hardware has no hourly charge, but eligible plan may be required); Vercel for frontend only, not this persistent 512M PyTorch runtime. Existing Vercel frontend: https://auro-intelligence-studio.vercel.app — separate from the native hosted checkpoint, not proof of v6 inference.

## Continue actual training

```sh
.venv/bin/python continual_512.py --resume --pretrain 4096 --align 512 --seq 96 --batch 2 --threads 6 --checkpoint-every 64 --max-seconds 28800 --skip-eval
```

The targets are cumulative. This begins additional pretraining before a final assistant-tuning phase. Use `--checkpoint-every` and `--max-seconds` to bound interruption risk. FP16 stored weights are rounded on resume; optimizer and RNG are saved. Copy the checkpoint directory to a separate version before continuing. The pretraining corpus has 2,713,210 tokens; a short training run samples only a tiny subset. Six authored assistant examples are not a real conversational curriculum; scale licensed/deduplicated human language and instruction data, then independent tests. Use `verify_512.py` against a saved checkpoint. Do not promote on loss alone. Fused projection modes are opt-in (`AURO_CPU_KERNEL_MODE=fused-fp32` or `fused-bf16`); measure on your CPU; reference remains default.

## Verify and restore split checkpoint archives

Download all parts and the manifest to the same directory, then run:

```sh
python restore_checkpoint.py --manifest /path/to/AURO-512M-Continual-v6-FP16-manifest.json --root /path/to/auro-studio
```

The helper verifies every part, joined archive, checkpoint SHA256 and safe ZIP entry names; refuses to overwrite an existing model. Add `--verify-only` for verification without extraction. A separate resume proof completes one real additional optimizer step from the stored state, without changing the v6 release. See `evidence/v6-resume-proof.json`.

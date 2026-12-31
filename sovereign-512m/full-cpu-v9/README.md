# AURO 512M v9 • CPU continuation experiment

The 18 transformer blocks, tied embedding and final normalization all participate in gradient descent. The 512,024,064 distinct parameters use FP32 training, gradient clipping and Adafactor. Resumable FP16 snapshots include optimizer state. Loading a snapshot rounds the training weights, so recovery is not bit-identical to uninterrupted FP32 training.

The public files contain code, aggregate measurements and hashes. Private weights and the original tokenizer are required. The v8 tools are separate and do not supply answers to the language-model evaluation. See SOURCES.md for provenance. This experiment is a small sample from the larger prepared corpus.

## Private recovery

Use Python 3.12 with the CPU build of PyTorch 2.16, NumPy and PyArrow. Use Node 24 for the tokenizer. Run commands from this directory. Keep checkpoints outside public version control.

For the standalone step-20 checkpoint put the three AURO-v9-full-20.pt.part files in this folder alongside full-parts.sha256, full.sha256 and tokenizer.json from the recovery kit. Run the following.

    python recover.py
    python chat.py AURO-v9-full-20.pt "Hello! What can you do?"

For a smaller intermediate delta, first reconstruct the original AURO-512M-SFT-v7.pt from its three private files using python assemble.py. Copy the tokenizer and tokens.jsonl from the chosen private delta archive. Do not extract the weights individually.

    python backup.py restore AURO-v9-step08.zip step8.pt
    python full.py 16 step8.pt

The loader checks the parent digest and the digest of all reconstructed tensor values. Use a trusted archive and check its digest in receipt8.json. The resume command writes step16.pt and will replace an existing output at that step.

## Reproduce

Run inside a fresh copy. Supply the v7 parent and its tokenizer. Allow room for raw data, filtered banks and snapshots. Run training, evaluation and verification sequentially on memory-constrained machines.

    bash fetch.sh
    python prepare.py
    node encode.mjs > tokens.jsonl
    sha256sum -c sources.sha256
    python bank.py
    python -m unittest -v test_v9
    python full.py 8
    python full.py 16 step8.pt
    python continue_bank.py step16.pt 4
    python evaluate.py AURO-512M-SFT-v7.pt bank-0.pt
    python chat.py bank-0.pt
    python reason.py

The first phase uses short financial and programming texts and masked dialogue targets. The second phase streams English, Spanish, Portuguese and French articles round-robin. The final argument of continue_bank.py is an absolute passage cursor, not a number of epochs. An example next bounded run is python continue_bank.py AURO-v9-full-20.pt 68. Increase the cursor up to 2200000 for the full stream. It reads one passage per update and caps training at the first 256 next-token positions of each passage. No accelerator is required. Long runs need substantial compute. Reaching the last cursor has not been demonstrated.

The bank trainer checks the bank files, resumes Adafactor and alternates bank-0.pt and bank-1.pt on the default 64-update interval. Copy the newest complete checkpoint to durable storage before starting another job. Run in a new output directory if preserving an older run. For the first phase, python backup.py 8 AURO-v9-step08.zip creates and verifies a delta against v7. The backup command waits for the requested step file.

## Evaluation limits

The six loss probes use one held-out example per domain. Financial source pages and dialogue trees are grouped across splits. Code paragraphs from the same two documents can appear on both sides. All test results are small diagnostics. The Python probes execute fixed reference expressions only. The model selects the next token, with a separate forced digit score. No generated code is executed. reason.py trains a separate embedding-based classifier to predict the first FinQA operation from the question. It does not solve entire statements.

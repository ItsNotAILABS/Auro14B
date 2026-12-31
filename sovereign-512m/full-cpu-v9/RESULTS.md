# AURO v9 CPU run • December 31, 2026

## What reached the optimizer
Twenty full-parameter Adafactor updates covered 20 unique inputs and 2,407 next-token targets. The first 16 inputs comprised four FinQA sentences, four Python tutorial passages, and two OpenAssistant pairs per language in English, Spanish, French and German. The final four inputs used one Wikipedia passage each in English, Spanish, Portuguese and French. Of the 2,200,000 prepared Wikipedia passages, 2,199,996 remain. This is a small full-model experiment. It does not establish training at corpus scale.

A memory interruption after step 13 required recovery from step 8. Lost updates were replayed and are counted once. The passage stage resumed from the saved step 16. Checkpoints store FP16 model tensors and optimizer state. Full v9 has 512,024,064 distinct parameters. Compared with v7, 476,268,673 FP16 values changed across all 164 tensors. The standalone checkpoint is 1,026,536,278 bytes. See audit.json, full.sha256, full-parts.sha256 and the private recovery kit.

## Results and limits
| Test | v7 | v9 |
|---|---:|---:|
| Mean negative log likelihood over 555 held-out targets, lower is better | 5.032 | 4.208 |
| Correct next tokens with preceding reference text | 145 | 167 |
| Python next token exactly matches expected digit | 0/4 | 0/4 |
| Finance next token exactly matches expected digit | 0/4 | 0/4 |
| Python choice constrained to digits | 2/4 | 1/4 |
| Finance choice constrained to digits | 1/4 | 1/4 |

Loss declined on all six individual examples. This is too small to infer generalization. The French greeting mixed English and French and reached the 28-token limit. Spanish produced a self-introduction. English drifted toward finance. The base model is unsuitable for autonomous finance, coding or user-facing assistance.

The independent 264,906-parameter FinQA classifier trained on 4,678 questions. It got 387 of 574 first operations right on an issuer-held-out subset of the training split, versus 183 for the majority class. This classifier is saved independently and did not improve the base model’s benchmark by providing answers. No external model was substituted.

## Continuation
Run training and evaluation sequentially. Continue from the full checkpoint with a small cursor increase and benchmark throughput before scaling. The corpus is mostly general reference material. Additional reviewed financial reports, licensed code and human conversations are needed for broader coverage. No long-running host, paid compute or public checkpoint release was started.

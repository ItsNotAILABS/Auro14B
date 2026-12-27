"""Model sizing and compute-budget planning; no capacity or throughput claims."""
from __future__ import annotations

import argparse
import json

from .config import ModelConfig, preset


def scale_budget(config: ModelConfig, *, tokens_per_parameter: float, sequence: int,
                 microbatch: int, accumulation: int, world_size: int,
                 effective_flops_per_second: float | None = None) -> dict:
    if min(tokens_per_parameter, sequence, microbatch, accumulation, world_size) <= 0:
        raise ValueError("planning assumptions must be positive")
    if sequence > config.max_seq_len or (effective_flops_per_second is not None and effective_flops_per_second <= 0):
        raise ValueError("invalid context or throughput")
    parameters = config.estimated_parameters()
    tokens = round(parameters * tokens_per_parameter)
    batch_tokens = sequence * microbatch * accumulation * world_size
    updates = (tokens + batch_tokens - 1) // batch_tokens
    # 6ND is a dense matmul approximation; add attention-only quadratic compute estimate.
    model_flops = 6 * parameters * tokens
    attention_flops = 12 * config.num_layers * config.hidden_size * sequence * tokens
    flops = model_flops + attention_flops
    return {
        "model_id": config.model_id, "model_parameters": parameters,
        "tokens_per_parameter_assumption": tokens_per_parameter, "target_tokens": tokens,
        "global_batch_tokens": batch_tokens, "optimizer_updates": updates,
        "approximate_training_flops": flops,
        "approximate_hours": flops / effective_flops_per_second / 3600 if effective_flops_per_second else None,
        "fp32_weights_bytes": 4 * parameters, "bf16_inference_weights_bytes": 2 * parameters,
        "fp32_adamw_weights_gradients_moments_bytes": 16 * parameters,
        "kv_cache_bf16_bytes_per_sequence": 4 * config.num_layers * config.kv_dim * sequence,
        "status": "PLAN_ONLY",
        "limitations": ["excludes activations, allocator overhead, communication and data IO",
                        "tokens-per-parameter is an experiment assumption, not an optimum",
                        "throughput must be measured; DDP replicates weights and state on every device",
                        "no FSDP implementation or certified distributed large-model run"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens-per-parameter", type=float, default=20)
    parser.add_argument("--sequence", type=int, default=1024)
    parser.add_argument("--microbatch", type=int, default=1)
    parser.add_argument("--accumulation", type=int, default=16)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--effective-tflops", type=float)
    args = parser.parse_args()
    print(json.dumps([scale_budget(preset(name), tokens_per_parameter=args.tokens_per_parameter,
                                   sequence=args.sequence, microbatch=args.microbatch,
                                   accumulation=args.accumulation, world_size=args.world_size,
                                   effective_flops_per_second=args.effective_tflops * 1e12 if args.effective_tflops is not None else None)
                      for name in ("500m", "2b", "4.5b", "8b", "14b")], indent=2))


if __name__ == "__main__":
    main()

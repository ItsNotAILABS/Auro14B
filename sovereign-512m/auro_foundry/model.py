from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig


@dataclass
class CausalLMOutput:
    logits: torch.Tensor | None
    loss: torch.Tensor | None = None


@dataclass
class DecodeCache:
    """Request-local KV storage, allocated lazily to the requested context."""
    owner: int
    capacity: int
    layers: list[tuple[torch.Tensor, torch.Tensor] | None]
    length: int = 0
    left_padding: torch.Tensor | None = None

    @property
    def allocated_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for pair in self.layers if pair is not None for t in pair)


class RMSNorm(nn.Module):
    def __init__(self, dimension: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dimension))
        self.eps = eps

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        dtype = value.dtype
        normalized = value.float() * torch.rsqrt(value.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (normalized * self.weight.float()).to(dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int, theta: float) -> None:
        super().__init__()
        if head_dim % 2:
            raise ValueError("RoPE head dimension must be even")
        frequencies = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        phase = torch.outer(positions, frequencies)
        self.register_buffer("cos", phase.cos(), persistent=False)
        self.register_buffer("sin", phase.sin(), persistent=False)

    def forward(self, query: torch.Tensor, key: torch.Tensor, offset: int = 0, *, positions=None) -> tuple[torch.Tensor, torch.Tensor]:
        if positions is None:
            sequence_length = query.size(-2)
            cos = self.cos[offset : offset + sequence_length].to(dtype=query.dtype, device=query.device)
            sin = self.sin[offset : offset + sequence_length].to(dtype=query.dtype, device=query.device)
            cos = cos[None, None, :, :]
            sin = sin[None, None, :, :]
        else:
            # Exact unpadded positions per request, not shifted RoPE phases.
            cos = self.cos[positions].to(dtype=query.dtype, device=query.device)[:, None, :, :]
            sin = self.sin[positions].to(dtype=query.dtype, device=query.device)[:, None, :, :]
        return _apply_rope(query, cos, sin), _apply_rope(key, cos, sin)


def _apply_rope(value: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    even = value[..., 0::2]
    odd = value[..., 1::2]
    rotated_even = even * cos - odd * sin
    rotated_odd = even * sin + odd * cos
    return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2)


def _repeat_kv(value: torch.Tensor, repeats: int) -> torch.Tensor:
    if repeats == 1:
        return value
    batch, heads, sequence, dimension = value.shape
    value = value[:, :, None, :, :].expand(batch, heads, repeats, sequence, dimension)
    return value.reshape(batch, heads * repeats, sequence, dimension)


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: ModelConfig, rope: RotaryEmbedding | None = None) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.kv_repeats = config.num_heads // config.num_kv_heads
        self.query = nn.Linear(config.hidden_size, config.num_heads * self.head_dim, bias=config.bias)
        self.key = nn.Linear(config.hidden_size, config.num_kv_heads * self.head_dim, bias=config.bias)
        self.value = nn.Linear(config.hidden_size, config.num_kv_heads * self.head_dim, bias=config.bias)
        self.output = nn.Linear(config.hidden_size, config.hidden_size, bias=config.bias)
        self.dropout = config.dropout
        self.rope = rope if rope is not None else RotaryEmbedding(config.head_dim, config.max_seq_len, config.rope_theta)

    def _project(self, hidden: torch.Tensor, offset: int = 0, *, positions=None):
        batch, sequence, _ = hidden.shape
        query = self.query(hidden).view(batch, sequence, self.num_heads, self.head_dim).transpose(1, 2)
        key = self.key(hidden).view(batch, sequence, self.num_kv_heads, self.head_dim).transpose(1, 2)
        value = self.value(hidden).view(batch, sequence, self.num_kv_heads, self.head_dim).transpose(1, 2)
        query, key = self.rope(query, key, offset, positions=positions)
        return query, key, value

    def _attend(self, query, key, value, *, mask=None, causal=True):
        kwargs = {"dropout_p": self.dropout if self.training else 0.0, "is_causal": causal}
        if mask is not None:
            kwargs["attn_mask"] = mask
        if (
            query.device.type == "cpu"
            and query.dtype == torch.float32
            and not torch.is_autocast_enabled("cpu")
            and query.size(-2) == 1
            and self.kv_repeats > 1
            and not self.training
            # A key-only per-row mask is invariant across repeated query heads,
            # unlike causal/chunk masks. It can broadcast across group positions.
            and (mask is None or (mask.dtype == torch.bool and mask.shape == (query.size(0), 1, 1, key.size(-2))))
            and not causal
        ):
            # During one-token decoding, every grouped query sees the same
            # entire KV cache. Map the repeated query heads to query positions
            # in each KV head: SDPA then attends all positions independently,
            # without physically repeating the key/value cache. This is NOT
            # valid for causal prefill, chunked masks, or training dropout.
            batch = query.size(0)
            grouped_query = query.reshape(batch, self.num_kv_heads, self.kv_repeats, self.head_dim)
            attended = F.scaled_dot_product_attention(grouped_query, key, value, attn_mask=mask, dropout_p=0.0, is_causal=False)
            attended = attended.reshape(batch, self.num_heads, 1, self.head_dim)
        elif query.device.type == "cuda" and self.kv_repeats > 1:
            try:
                attended = F.scaled_dot_product_attention(query, key, value, enable_gqa=True, **kwargs)
            except (TypeError, NotImplementedError):
                attended = F.scaled_dot_product_attention(query, _repeat_kv(key, self.kv_repeats), _repeat_kv(value, self.kv_repeats), **kwargs)
        else:
            attended = F.scaled_dot_product_attention(query, _repeat_kv(key, self.kv_repeats), _repeat_kv(value, self.kv_repeats), **kwargs)
        batch, _, sequence, _ = query.shape
        return self.output(attended.transpose(1, 2).contiguous().view(batch, sequence, -1))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self._attend(*self._project(hidden))

    def forward_cached(self, hidden: torch.Tensor, cache: DecodeCache, layer: int) -> torch.Tensor:
        offset = cache.length
        if cache.left_padding is None:
            query, key, value = self._project(hidden, offset)
        else:
            positions = (torch.arange(offset, offset + hidden.size(1), device=hidden.device)[None, :] - cache.left_padding[:, None]).clamp_min(0)
            query, key, value = self._project(hidden, offset, positions=positions)
        end = offset + key.size(-2)
        pair = cache.layers[layer]
        if pair is None:
            shape = (key.size(0), self.num_kv_heads, cache.capacity, self.head_dim)
            pair = (torch.empty(shape, dtype=key.dtype, device=key.device), torch.empty(shape, dtype=value.dtype, device=value.device))
            cache.layers[layer] = pair
        keys, values = pair
        if keys.size(0) != key.size(0) or keys.device != key.device or keys.dtype != key.dtype:
            raise ValueError("cache batch/device/dtype differs from request")
        keys[:, :, offset:end, :].copy_(key)
        values[:, :, offset:end, :].copy_(value)
        # Padded batches have a different first valid key in each row. Exclude
        # dummy keys on every layer; dummy prefill queries attend only themselves
        # so no all-masked softmax can contaminate later layers.
        if cache.left_padding is not None:
            kpos = torch.arange(end, device=query.device)[None, None, None, :]
            pad = cache.left_padding[:, None, None, None]
            mask = kpos >= pad
            if query.size(-2) > 1:
                qpos = torch.arange(offset, end, device=query.device)[None, None, :, None]
                mask = (mask & (kpos <= qpos)) | ((qpos < pad) & (kpos == qpos))
            return self._attend(query, keys[:, :, :end], values[:, :, :end], mask=mask, causal=False)
        # SDPA causal mask aligns top-left for rectangular attention, not to past length.
        if offset == 0:
            return self._attend(query, keys[:, :, :end], values[:, :, :end], causal=True)
        mask = None
        if query.size(-2) > 1:
            qpos = torch.arange(offset, end, device=query.device)
            kpos = torch.arange(end, device=query.device)
            mask = kpos[None, :] <= qpos[:, None]
        return self._attend(query, keys[:, :, :end], values[:, :, :end], mask=mask, causal=False)


class SwiGLU(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.bias)
        self.up = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.bias)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.bias)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(hidden)) * self.up(hidden))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig, rope: RotaryEmbedding | None = None) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.hidden_size, config.norm_eps)
        self.attention = GroupedQueryAttention(config, rope)
        self.mlp_norm = RMSNorm(config.hidden_size, config.norm_eps)
        self.mlp = SwiGLU(config)
        self.residual_dropout = nn.Dropout(config.dropout)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = hidden + self.residual_dropout(self.attention(self.attention_norm(hidden)))
        return hidden + self.residual_dropout(self.mlp(self.mlp_norm(hidden)))

    def forward_cached(self, hidden: torch.Tensor, cache: DecodeCache, layer: int) -> torch.Tensor:
        hidden = hidden + self.attention.forward_cached(self.attention_norm(hidden), cache, layer)
        return hidden + self.mlp(self.mlp_norm(hidden))


class AuroForCausalLM(nn.Module):
    """Native decoder-only Auro text-generation model.

    This is the same implementation for micro, local, 14B, and 206.7B configs.
    Large lanes are instantiated only when the operator has registered enough
    capacity through the MESIE training fabric.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        rope = RotaryEmbedding(config.head_dim, config.max_seq_len, config.rope_theta)
        self.layers = nn.ModuleList(TransformerBlock(config, rope) for _ in range(config.num_layers))
        self.final_norm = RMSNorm(config.hidden_size, config.norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.token_embedding.weight
        self.apply(self._initialize)
        self._scale_residual_projections()

    def _initialize(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def _scale_residual_projections(self) -> None:
        standard_deviation = 0.02 / math.sqrt(2 * self.config.num_layers)
        for block in self.layers:
            nn.init.normal_(block.attention.output.weight, mean=0.0, std=standard_deviation)
            nn.init.normal_(block.mlp.down.weight, mean=0.0, std=standard_deviation)

    def forward(
        self, input_ids: torch.Tensor, targets: torch.Tensor | None = None, *, loss_only: bool = False
    ) -> CausalLMOutput:
        """Compute dense logits by default.

        With loss_only, callers explicitly opt out of logits. On CPU and
        sufficiently sparse supervision, omit final norm/vocabulary projection
        for ignored positions, without changing causal backbone computation.
        """
        if loss_only and targets is None:
            raise ValueError("loss_only requires targets")
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.size(1) > self.config.max_seq_len:
            raise ValueError("input sequence exceeds configured context window")
        hidden = self.dropout(self.token_embedding(input_ids))
        for layer in self.layers:
            if self.config.gradient_checkpointing and self.training:
                hidden = checkpoint(layer, hidden, use_reentrant=False)
            else:
                hidden = layer(hidden)
        if (
            loss_only and targets is not None
            and hidden.device.type == "cpu"
            and hidden.dtype == torch.float32 and self.lm_head.weight.dtype == torch.float32
            and not torch.is_autocast_enabled("cpu")
            and targets.device == hidden.device and targets.dtype == torch.long
            and targets.numel() == input_ids.numel()
            and not torch.compiler.is_compiling()
        ):
            flat_targets = targets.reshape(-1)
            keep = flat_targets.ne(-100)
            active = int(keep.sum())
            # Dense, all-ignore and non-finite activation paths retain legacy CE behavior.
            # Selection/reduction order can yield tiny floating-point differences.
            if 0 < active <= flat_targets.numel() // 2 and bool(torch.isfinite(hidden).all()):
                kept_hidden = hidden.reshape(-1, hidden.size(-1))[keep]
                logits = self.lm_head(self.final_norm(kept_hidden))
                loss = F.cross_entropy(logits, flat_targets[keep], ignore_index=-100)
                return CausalLMOutput(logits=None, loss=loss)
        logits = self.lm_head(self.final_norm(hidden))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        return CausalLMOutput(logits=None if loss_only else logits, loss=loss)

    def new_decode_cache(self, capacity: int) -> DecodeCache:
        if not 1 <= capacity <= self.config.max_seq_len:
            raise ValueError("cache capacity exceeds configured context")
        return DecodeCache(id(self), capacity, [None] * self.config.num_layers)

    @torch.no_grad()
    def forward_cached(self, input_ids: torch.Tensor, cache: DecodeCache, *, last_only: bool = False) -> CausalLMOutput:
        if self.training:
            raise RuntimeError("cached forward is inference-only")
        if cache.owner != id(self) or len(cache.layers) != len(self.layers):
            raise ValueError("cache belongs to a different model")
        if input_ids.ndim != 2 or input_ids.shape[1] == 0 or cache.length + input_ids.shape[1] > cache.capacity:
            raise ValueError("invalid cached input or context capacity exceeded")
        if cache.left_padding is not None:
            pad = cache.left_padding
            if pad.shape != (input_ids.size(0),) or pad.device != input_ids.device or pad.dtype != torch.long:
                raise ValueError("cache padding differs from request")
            if cache.length == 0 and bool(((pad < 0) | (pad >= input_ids.size(1))).any()):
                raise ValueError("every padded request needs a nonempty prompt")
        hidden = self.token_embedding(input_ids)
        for i, layer in enumerate(self.layers):
            hidden = layer.forward_cached(hidden, cache, i)
        logits = self.lm_head(self.final_norm(hidden[:, -1:, :] if last_only else hidden))
        cache.length += input_ids.shape[1]
        return CausalLMOutput(logits)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int | None = 50,
        top_p: float | None = 0.95,
        repetition_penalty: float = 1.05,
        eos_token_id: int | None = None,
        generator: torch.Generator | None = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        self.eval()
        cache = None
        capacity = min(self.config.max_seq_len, input_ids.shape[1] + max_new_tokens)
        for _ in range(max_new_tokens):
            context = input_ids[:, -self.config.max_seq_len :]
            if use_cache:
                if cache is None or cache.length >= capacity:
                    # Preserve legacy sliding-window semantics exactly: rebuild positions
                    # when the window moves rather than evicting already-contextualized K/V.
                    cache = self.new_decode_cache(capacity)
                    logits = self.forward_cached(context, cache, last_only=True).logits[:, -1, :]
                else:
                    logits = self.forward_cached(input_ids[:, -1:], cache, last_only=True).logits[:, -1, :]
            else:
                logits = self(context).logits[:, -1, :]
            if repetition_penalty != 1.0:
                for row in range(input_ids.size(0)):
                    seen = torch.unique(input_ids[row])
                    values = logits[row, seen]
                    logits[row, seen] = torch.where(values < 0, values * repetition_penalty, values / repetition_penalty)
            if temperature <= 0:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None and top_k > 0:
                    threshold = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1, None]
                    logits = logits.masked_fill(logits < threshold, float("-inf"))
                if top_p is not None and 0 < top_p < 1:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    probabilities = F.softmax(sorted_logits, dim=-1)
                    cumulative = probabilities.cumsum(dim=-1)
                    remove = cumulative > top_p
                    remove[:, 1:] = remove[:, :-1].clone()
                    remove[:, 0] = False
                    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                    logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_indices, sorted_logits)
                probabilities = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1, generator=generator)
            input_ids = torch.cat((input_ids, next_token), dim=1)
            if eos_token_id is not None and bool(torch.all(next_token.eq(eos_token_id))):
                break
        return input_ids

    @torch.no_grad()
    def generate_many_greedy(
        self,
        prompts: list[list[int]],
        *,
        max_new_tokens: int | list[int] = 128,
        eos_token_id: int | None = None,
        pad_token_id: int = 0,
        max_batch_size: int = 8,
        max_batch_cache_bytes: int = 64 * 1024 * 1024,
    ) -> list[list[int]]:
        """Bounded, independent greedy requests; return new tokens, in input order.

        Batches similar requests to share model calls and matrix products. Each
        request stops independently at EOS or its budget. Existing single-request
        generate() remains the fallback for rollover, unsupported precision or
        device, and singleton groups. No global KV or network scheduler state.
        Greedy only; equivalent to temperature=0, repetition_penalty=1.0.
        Multi-request groups honor max_batch_cache_bytes (KV tensors only).
        """
        if type(prompts) is not list or type(max_batch_size) is not int or not 1 <= max_batch_size <= 16:
            raise ValueError("prompts must be a list; max_batch_size must be 1..16")
        if type(max_batch_cache_bytes) is not int or max_batch_cache_bytes < 1:
            raise ValueError("max_batch_cache_bytes must be a positive integer")
        budgets = [max_new_tokens] * len(prompts) if type(max_new_tokens) is int else max_new_tokens
        if type(budgets) is not list or len(budgets) != len(prompts) or any(type(n) is not int or n < 0 for n in budgets):
            raise ValueError("each request needs a nonnegative integer token budget")
        valid_id = lambda x: type(x) is int and 0 <= x < self.config.vocab_size
        if not valid_id(pad_token_id) or (eos_token_id is not None and not valid_id(eos_token_id)):
            raise ValueError("invalid pad/EOS token")
        if any(type(p) is not list or not p or not all(valid_id(t) for t in p) for p in prompts):
            raise ValueError("each prompt must be a nonempty list of valid token IDs")
        self.eval()
        results: list[list[int]] = [[] for _ in prompts]
        device = self.token_embedding.weight.device
        supports_batch = (
            device.type == "cpu"
            and self.token_embedding.weight.dtype == torch.float32
            and not torch.is_autocast_enabled("cpu")
            and not torch.compiler.is_compiling()
        )

        def serial(i: int) -> None:
            ids = torch.tensor([prompts[i]], dtype=torch.long, device=device)
            output = self.generate(ids, max_new_tokens=budgets[i], temperature=0,
                                   top_k=None, top_p=None, repetition_penalty=1.0,
                                   eos_token_id=eos_token_id)
            results[i] = output[0, len(prompts[i]):].tolist()

        eligible = []
        for i, (p, n) in enumerate(zip(prompts, budgets)):
            if n == 0:
                continue
            if not supports_batch or len(p) + n > self.config.max_seq_len:
                serial(i)
            else:
                eligible.append(i)
        # Bucket by budget and length; retain at most 2x length/budget spread.
        # This limits padding and wasted tokens for already-completed requests.
        eligible.sort(key=lambda i: (budgets[i], len(prompts[i])))
        group: list[int] = []
        # Exact KV tensor storage estimate, excluding activations and allocator
        # overhead. The cap governs multi-request groups, not serial fallback.
        kv_bytes_per_position = (2 * self.config.num_layers * self.config.num_kv_heads
                                 * self.config.head_dim * self.token_embedding.weight.element_size())

        def run_group(indices: list[int]) -> None:
            if not indices:
                return
            if len(indices) == 1:
                serial(indices[0])
                return
            lengths = [len(prompts[i]) for i in indices]
            width = max(lengths)
            rounds = max(budgets[i] for i in indices)
            ids = torch.tensor([[pad_token_id] * (width - len(prompts[i])) + prompts[i] for i in indices],
                               dtype=torch.long, device=device)
            cache = self.new_decode_cache(width + rounds)
            if min(lengths) != width:
                cache.left_padding = torch.tensor([width - n for n in lengths], dtype=torch.long, device=device)
            logits = self.forward_cached(ids, cache, last_only=True).logits[:, -1, :]
            done = [False] * len(indices)
            for step in range(rounds):
                selected = logits.argmax(dim=-1).tolist()
                for row, (i, token) in enumerate(zip(indices, selected)):
                    if done[row]:
                        selected[row] = pad_token_id
                        continue
                    results[i].append(token)
                    done[row] = step + 1 >= budgets[i] or token == eos_token_id
                if all(done):
                    break
                # Keep completed rows private and inert; attention never crosses batch rows.
                token_ids = torch.tensor(selected, dtype=torch.long, device=device)[:, None]
                logits = self.forward_cached(token_ids, cache, last_only=True).logits[:, -1, :]

        for i in eligible:
            proposed = group + [i]
            lengths = [len(prompts[j]) for j in proposed]
            steps = [budgets[j] for j in proposed]
            if group and (
                len(proposed) > max_batch_size
                or max(lengths) + max(steps) > self.config.max_seq_len
                or len(proposed) * (max(lengths) + max(steps)) * kv_bytes_per_position > max_batch_cache_bytes
                or max(lengths) > 2 * min(lengths)
                or max(steps) > 2 * min(steps)
            ):
                run_group(group)
                group = []
            group.append(i)
        run_group(group)
        return results

    def parameter_report(self) -> dict[str, Any]:
        total = sum(parameter.numel() for parameter in self.parameters())
        trainable = sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
        return {
            "model_id": self.config.model_id,
            "parameters": total,
            "trainable_parameters": trainable,
            "config_estimate": self.config.estimated_parameters(),
            "dtype": str(next(self.parameters()).dtype),
        }


from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .config import ModelConfig, TrainConfig
from .model import AuroForCausalLM
from .tokenizer import AuroBPETokenizer
from .training import _sha256_file


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(checkpoint: str | Path, device: str = "auto") -> tuple[AuroForCausalLM, AuroBPETokenizer, dict[str, Any], torch.device]:
    path = Path(checkpoint).expanduser().resolve()
    sidecar = path.with_suffix(path.suffix + ".sha256")
    if sidecar.exists() and sidecar.read_text().strip() != _sha256_file(path):
        raise ValueError("checkpoint hash mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    raw_config = payload.get("config") or payload.get("train_config")
    if raw_config:
        train_config = TrainConfig.from_dict(raw_config)
        model_config = train_config.model
        tokenizer_path = Path(train_config.tokenizer_path)
    else:
        model_config = ModelConfig.from_dict(payload["model_config"])
        tokenizer_path = Path(payload.get("tokenizer_path", "tokenizer.json"))
    if (path.parent / "tokenizer.json").exists():
        tokenizer_path = path.parent / "tokenizer.json"
    elif not tokenizer_path.is_absolute():
        tokenizer_path = (path.parent / tokenizer_path).resolve()
    tokenizer = AuroBPETokenizer.load(tokenizer_path)
    if payload.get("evidence", {}).get("tokenizer_sha256", tokenizer.digest()) != tokenizer.digest():
        raise ValueError("checkpoint tokenizer hash mismatch")
    if tokenizer.vocab_size != model_config.vocab_size:
        raise ValueError("checkpoint vocabulary does not match tokenizer")
    model = AuroForCausalLM(model_config)
    if payload.get("schema") == "auro.quantized.v1":
        from .quantized import restore_into
        restore_into(model, payload["quantized"])
    else:
        model.load_state_dict(payload["model"])
    target = resolve_device(device)
    model.to(target).eval()
    metadata = {
        "id": model_config.model_id,
        "model_id": model_config.model_id,
        "checkpoint": str(path),
        "step": int(payload.get("step", 0)),
        "tokens_seen": int(payload.get("tokens_seen", 0)),
        "parameters": model.parameter_report()["parameters"],
        "device": str(target),
        "weight_format": payload.get("weight_format", "float32"),
        "execution_precision": "float32",
        "tokenizer": str(tokenizer_path),
    }
    return model, tokenizer, metadata, target


class TextGenerator:
    def __init__(self, checkpoint: str | Path, *, device: str = "auto") -> None:
        self.model, self.tokenizer, self.metadata, self.device = load_model(checkpoint, device)

    @torch.no_grad()
    def generate(self, prompt: str, *, max_new_tokens: int = 128, temperature: float = 0.8, top_k: int = 50, top_p: float = 0.95, repetition_penalty: float = 1.05) -> str:
        token_ids = self.tokenizer.encode(prompt, add_bos=True)
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        output = self.model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            eos_token_id=self.tokenizer.eos_id,
        )
        generated = output[0, len(token_ids):].tolist()
        return self.tokenizer.decode(generated).strip()

    @torch.no_grad()
    def generate_many_greedy(self, prompts: list[str], *, max_new_tokens: int | list[int] = 128, max_batch_size: int = 8, max_batch_cache_bytes: int = 64 * 1024 * 1024) -> list[str]:
        """Generate independent greedy continuations for a bounded batch of text prompts."""
        ids = [self.tokenizer.encode(prompt, add_bos=True) for prompt in prompts]
        outputs = self.model.generate_many_greedy(ids, max_new_tokens=max_new_tokens,
                                                  eos_token_id=self.tokenizer.eos_id, pad_token_id=self.tokenizer.pad_id,
                                                  max_batch_size=max_batch_size, max_batch_cache_bytes=max_batch_cache_bytes)
        return [self.tokenizer.decode(tokens).strip() for tokens in outputs]

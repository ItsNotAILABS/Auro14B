from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from .config import TrainConfig
from .dataset import TokenBlockDataset, verify_dataset
from .model import AuroForCausalLM


@dataclass(frozen=True)
class TrainingResult:
    run_dir: str
    final_checkpoint: str
    steps: int
    train_loss: float
    validation_loss: float | None
    tokens_seen: int
    duration_seconds: float
    receipt_path: str

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _distributed() -> tuple[bool, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return world_size > 1, world_size, rank, local_rank


def _resolve_device(requested: str, local_rank: int) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda", local_rank)
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _precision(config: TrainConfig, device: torch.device) -> tuple[torch.dtype, bool]:
    if config.precision == "fp32" or device.type == "cpu":
        return torch.float32, False
    if config.precision == "bf16" or (config.precision == "auto" and device.type == "cuda" and torch.cuda.is_bf16_supported()):
        return torch.bfloat16, False
    return torch.float16, device.type == "cuda"


def _schedule(step: int, config: TrainConfig) -> float:
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / max(config.warmup_steps, 1)
    progress = (step - config.warmup_steps) / max(config.max_steps - config.warmup_steps - 1, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
    return config.min_learning_rate + cosine * (config.learning_rate - config.min_learning_rate)


def save_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler | None,
    config: TrainConfig,
    step: int,
    tokens_seen: int,
    best_validation_loss: float | None,
    evidence: dict | None = None,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw_model = model.module if hasattr(model, "module") else model
    raw_model = getattr(raw_model, "_orig_mod", raw_model)
    temporary = target.with_suffix(target.suffix + ".tmp")
    torch.save(
        {
            "schema": "auro.foundry.checkpoint.v2",
            "evidence": evidence or {},
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "config": config.to_dict(),
            "step": step,
            "tokens_seen": tokens_seen,
            "best_validation_loss": best_validation_loss,
            "torch_version": str(torch.__version__),
        },
        temporary,
    )
    temporary.replace(target)
    target.with_suffix(target.suffix + ".sha256").write_text(_sha256_file(target) + "\n", encoding="utf-8")
    return target


def load_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.cuda.amp.GradScaler | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    checkpoint_path = Path(path)
    sidecar = checkpoint_path.with_suffix(checkpoint_path.suffix + ".sha256")
    if sidecar.exists() and sidecar.read_text(encoding="utf-8").strip() != _sha256_file(checkpoint_path):
        raise ValueError("checkpoint hash mismatch")
    payload = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    raw_model = model.module if hasattr(model, "module") else model
    getattr(raw_model, "_orig_mod", raw_model).load_state_dict(payload["model"])
    if optimizer is not None and payload.get("optimizer"):
        optimizer.load_state_dict(payload["optimizer"])
    if scaler is not None and payload.get("scaler"):
        scaler.load_state_dict(payload["scaler"])
    return payload


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device, *, batches: int, dtype: torch.dtype) -> float:
    model.eval()
    losses: list[float] = []
    counts: list[int] = []
    autocast = torch.autocast(device_type=device.type, dtype=dtype) if device.type in {"cuda", "cpu"} and dtype != torch.float32 else contextlib.nullcontext()
    for index, (inputs, targets) in enumerate(loader):
        if index >= batches:
            break
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with autocast:
            output = model(inputs, targets)
        if output.loss is not None:
            counts.append(int(targets.numel()))
            losses.append(float(output.loss.detach().cpu()) * counts[-1])
    model.train()
    return sum(losses) / sum(counts) if losses else float("nan")


def train(config: TrainConfig, *, initialize_from: str | Path | None = None) -> TrainingResult:
    """One step = one successful optimizer update, with deterministic data cursor."""
    config.validate()
    if initialize_from and config.resume_from:
        raise ValueError("weight initialization and exact resume are mutually exclusive")
    distributed, world_size, rank, local_rank = _distributed()
    if config.strategy == "fsdp":
        raise NotImplementedError("FSDP is not implemented; do not launch a large lane as DDP")
    if (config.strategy == "ddp" and not distributed) or (config.strategy == "single" and distributed):
        raise ValueError("strategy and torchrun world size disagree")
    if distributed and not torch.distributed.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        torch.distributed.init_process_group(backend=backend)
    device = _resolve_device(config.device, local_rank)
    if device.type == "cuda":
        if distributed:
            device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    dtype, use_scaler = _precision(config, device)
    if config.precision not in {"auto", "fp32"} and device.type != "cuda":
        raise ValueError("explicit mixed precision currently requires CUDA")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    dataset_manifest = verify_dataset(config.dataset_dir, config.tokenizer_path, config.model.vocab_size)
    from .tokenizer import AuroBPETokenizer
    tokenizer = AuroBPETokenizer.load(config.tokenizer_path)
    evidence = {"dataset_sha256": dataset_manifest["manifest_sha256"], "tokenizer_sha256": tokenizer.digest(),
                "world_size": world_size, "step_unit": "optimizer_update",
                "tokenizer_train_split_verified": dataset_manifest["tokenizer_train_split_verified"]}
    run_dir = Path(config.output_dir) / config.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        config.save(run_dir / "train-config.json")
        tokenizer.save(run_dir / "tokenizer.json")
    train_dataset = TokenBlockDataset(Path(config.dataset_dir) / "train.bin", config.sequence_length)
    validation_dataset = TokenBlockDataset(Path(config.dataset_dir) / "validation.bin", config.sequence_length)
    # DistributedSampler explicitly used even on single rank for deterministic epochs.
    sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank,
                                 shuffle=True, seed=config.seed, drop_last=True)
    loader = DataLoader(train_dataset, batch_size=config.micro_batch_size, sampler=sampler,
                        drop_last=True, pin_memory=device.type == "cuda", generator=torch.Generator().manual_seed(config.seed))
    if len(loader) == 0:
        raise ValueError("not enough training blocks for a complete global microbatch")
    validation_loader = DataLoader(validation_dataset, batch_size=config.micro_batch_size, shuffle=False,
                                   generator=torch.Generator().manual_seed(config.seed))
    if config.metadata.get("packed_cpu_batching", False):
        if device.type != "cpu":
            raise ValueError("packed_cpu_batching is CPU-only")
        from .packed_data import PackedBatchLoader
        loader = PackedBatchLoader(train_dataset, config.micro_batch_size, sampler=sampler, drop_last=True)
        validation_loader = PackedBatchLoader(validation_dataset, config.micro_batch_size)
        evidence["input_pipeline"] = "vectorized_packed_cpu"
    raw_model = AuroForCausalLM(config.model).to(device)
    if initialize_from:
        parent_path = Path(initialize_from).resolve()
        if not parent_path.with_suffix(parent_path.suffix + ".sha256").is_file():
            raise ValueError("warm start requires parent checkpoint hash sidecar")
        parent = load_checkpoint(parent_path, model=raw_model, map_location=device)
        parent_cfg = TrainConfig.from_dict(parent["config"])
        if parent_cfg.model.to_dict() != config.model.to_dict():
            raise ValueError("warm-start architecture mismatch")
        if parent.get("evidence", {}).get("tokenizer_sha256") != tokenizer.digest():
            raise ValueError("warm-start tokenizer identity mismatch")
        evidence["weight_initialization"] = {
            "parent_checkpoint_sha256": _sha256_file(parent_path),
            "parent_step": int(parent["step"]),
            "parent_tokens_seen": int(parent["tokens_seen"]),
            "parent_dataset_sha256": parent.get("evidence", {}).get("dataset_sha256"),
            "optimizer_reset": True,
            "new_data_cursor": True,
        }
        del parent
    # No decay for norms and biases; matrix/embedding weights are decayed.
    decay, no_decay = [], []
    for param in raw_model.parameters():
        (decay if param.ndim >= 2 else no_decay).append(param)
    groups = [{"params": decay, "weight_decay": config.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    if config.optimizer == "adafactor":
        if not hasattr(torch.optim, "Adafactor"):
            raise RuntimeError("Adafactor requires PyTorch with native Adafactor support")
        optimizer = torch.optim.Adafactor(groups, lr=config.learning_rate)
    else:
        optimizer = torch.optim.AdamW(groups, lr=config.learning_rate, betas=(config.beta1, config.beta2),
                                      eps=config.optimizer_epsilon)
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    start_step = tokens_seen = 0
    best_validation_loss = None
    history = []
    if config.resume_from:
        payload = load_checkpoint(config.resume_from, model=raw_model, optimizer=optimizer, scaler=scaler, map_location=device)
        prior = TrainConfig.from_dict(payload["config"])
        if payload.get("schema") != "auro.foundry.checkpoint.v2":
            raise ValueError("legacy checkpoint cannot exactly resume; use explicit weight migration")
        prior_evidence = payload.get("evidence", {})
        if any(prior_evidence.get(key) != value for key, value in evidence.items()):
            raise ValueError("resume dataset/tokenizer/world-size identity mismatch")
        mutable = {"max_steps", "resume_from", "output_dir", "run_name", "dataset_dir", "tokenizer_path",
                   "eval_interval", "eval_batches", "checkpoint_interval", "log_interval", "metadata"}
        if any(value != prior.to_dict().get(key) for key, value in config.to_dict().items() if key not in mutable):
            raise ValueError("resume changes training geometry or optimizer settings")
        start_step = int(payload["step"])
        tokens_seen = int(payload["tokens_seen"])
        best_validation_loss = payload["best_validation_loss"]
        history = prior_evidence.get("history", [])
    if start_step >= config.max_steps:
        raise ValueError("max_steps must exceed the resumed optimizer step")
    model = torch.compile(raw_model) if config.compile_model else raw_model
    if distributed:
        model = DistributedDataParallel(model, device_ids=[local_rank] if device.type == "cuda" else None)
    def positioned_iterator(microbatch: int):
        epoch, offset = divmod(microbatch, len(loader))
        sampler.set_epoch(epoch)
        iterator = iter(loader)
        for _ in range(offset):
            next(iterator)
        return iterator

    micro = start_step * config.gradient_accumulation_steps
    iterator = positioned_iterator(micro)
    started = time.time()
    final_loss = 0.0
    final_validation = None

    def save(path, step):
        return save_checkpoint(path, model=raw_model, optimizer=optimizer, scaler=scaler,
                               config=config, step=step, tokens_seen=tokens_seen,
                               best_validation_loss=best_validation_loss,
                               evidence=evidence | {"history": history})

    for step in range(start_step, config.max_steps):
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        local_tokens = 0
        for accumulation in range(config.gradient_accumulation_steps):
            if micro and micro % len(loader) == 0 and micro != start_step * config.gradient_accumulation_steps:
                iterator = positioned_iterator(micro)
            inputs, targets = next(iterator)
            inputs, targets = inputs.to(device), targets.to(device)
            # Reconstruct dropout/randomness from optimizer step, rank and microbatch.
            torch.manual_seed(config.seed + micro * world_size + rank + 1)
            sync = model.no_sync() if distributed and accumulation + 1 < config.gradient_accumulation_steps else contextlib.nullcontext()
            autocast = torch.autocast(device_type=device.type, dtype=dtype) if dtype != torch.float32 and device.type == "cuda" else contextlib.nullcontext()
            with sync:
                with autocast:
                    output = model(inputs, targets)
                    loss = output.loss / config.gradient_accumulation_steps
                scaler.scale(loss).backward()
            loss_sum += float(output.loss.detach())
            local_tokens += inputs.numel()
            micro += 1
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        if not bool(torch.isfinite(norm)):
            raise FloatingPointError("nonfinite gradient; stopped before corrupting checkpoint")
        lr = _schedule(step, config)
        for group in optimizer.param_groups:
            group["lr"] = lr
        scaler.step(optimizer)
        scaler.update()
        stats = torch.tensor([loss_sum, local_tokens], dtype=torch.float64, device=device)
        if distributed:
            torch.distributed.all_reduce(stats)
        tokens_seen += int(stats[1].item())
        final_loss = stats[0].item() / (config.gradient_accumulation_steps * world_size)
        if not math.isfinite(final_loss):
            raise FloatingPointError("nonfinite training loss")
        current = {"step": step + 1, "loss": final_loss, "tokens_seen": tokens_seen, "lr": lr,
                   "gradient_norm": float(norm)}
        if (step + 1) % config.eval_interval == 0 or step + 1 == config.max_steps:
            final_validation = evaluate(raw_model, validation_loader, device, batches=config.eval_batches, dtype=dtype)
            if not math.isfinite(final_validation):
                raise FloatingPointError("nonfinite validation loss")
            current["validation_loss"] = final_validation
        history.append(current)
        if rank == 0 and final_validation is not None and "validation_loss" in current:
            if best_validation_loss is None or final_validation < best_validation_loss:
                best_validation_loss = final_validation
                save(run_dir / "best.pt", step + 1)
        if rank == 0 and (step + 1) % config.log_interval == 0:
            print(json.dumps(current), flush=True)
        if rank == 0 and ((step + 1) % config.checkpoint_interval == 0 or step + 1 == config.max_steps):
            save(run_dir / f"step-{step + 1:08d}.pt", step + 1)

    final_checkpoint = run_dir / "final.pt"
    receipt_path = run_dir / "training-receipt.json"
    if rank == 0:
        save(final_checkpoint, config.max_steps)
        receipt = {
            "schema": "auro.foundry.training_receipt.v2", "run_name": config.run_name,
            "model": config.model.to_dict(), "steps": config.max_steps,
            "optimizer_updates_this_run": config.max_steps - start_step,
            "optimizer": config.optimizer, "schedule_horizon": config.max_steps,
            "tokens_seen": tokens_seen, "train_loss": final_loss, "validation_loss": final_validation,
            "duration_seconds": round(time.time() - started, 3), "checkpoint": str(final_checkpoint.resolve()),
            "checkpoint_sha256": _sha256_file(final_checkpoint), "device": str(device), "dtype": str(dtype),
            "effective_global_batch_tokens": config.sequence_length * config.micro_batch_size * config.gradient_accumulation_steps * world_size,
            **evidence, "history": history,
        }
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    if distributed:
        torch.distributed.barrier()
    return TrainingResult(str(run_dir), str(final_checkpoint), config.max_steps, final_loss, final_validation,
                          tokens_seen, time.time() - started, str(receipt_path))

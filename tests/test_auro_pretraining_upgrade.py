"""Regression tests for non-leaking pretraining and exact update semantics."""
import json
from pathlib import Path
from dataclasses import replace
import pytest

from auro_foundry.tokenizer import AuroBPETokenizer
from auro_foundry.dataset import fit_tokenizer, split_plan, prepare_token_dataset, verify_dataset
from auro_foundry.config import ModelConfig, TrainConfig, preset
from auro_foundry.scaling import scale_budget


def fixture_corpus(tmp_path):
    path = tmp_path / "corpus.jsonl"
    rows = [{"text": f"Document {i}: código, の, mathematical reasoning. def value_{i}():\n    return {i} + 2\n" * 50,
             "domain": "code" if i % 2 else "prose"} for i in range(12)]
    rows += [rows[0], {"text": "api_key=THIS_IS_A_FAKE_SECRET_123"}]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return path


def test_canonical_integrity(tmp_path):
    tok = AuroBPETokenizer.canonical_v2()
    tok.train(["abc café 世界\n    /src/module.py " * 30], vocab_size=320)
    assert tok.special_to_id["<system>"] == 3
    assert tok.special_to_id["<oro>"] == 274
    for text in ("café 中文 😀", "\x00\r\n\t    ", "<system>abc<oro>", "".join(chr(i) for i in range(256))):
        ids = tok.encode(text)
        assert tok.decode(ids) == text
        assert not set(ids) & set(tok.special_to_id.values())
    assert tok.decode([3, *tok.encode("x"), 5], keep_special=True) == "<system>x<assistant>"
    with pytest.raises(ValueError):
        tok.decode([100000])
    with pytest.raises(ValueError):
        tok.train(["again"])
    path = tok.save(tmp_path / "tok.json")
    assert AuroBPETokenizer.load(path).digest() == tok.digest()
    payload = json.loads(path.read_text())
    payload["token_bytes_hex"]["16"] = "01"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        AuroBPETokenizer.load(path)


def test_split_and_provenance(tmp_path):
    corpus = fixture_corpus(tmp_path)
    deny = tmp_path / "deny.jsonl"
    deny.write_text(corpus.read_text().splitlines()[1] + "\n")
    train, validation, proof = split_plan(corpus, .2, contamination_path=deny)
    assert train.isdisjoint(validation)
    assert proof["duplicate_records_dropped"] == 1
    assert proof["secret_records_dropped"] == 1
    assert proof["exact_contamination_records_dropped"] == 1
    tokenizer = tmp_path / "tokenizer.json"
    fit_tokenizer(corpus, tokenizer, vocab_size=320, validation_fraction=.2, contamination_path=deny)
    dataset = tmp_path / "dataset"
    manifest = prepare_token_dataset(corpus, tokenizer, dataset, validation_fraction=.2, contamination_path=deny)
    assert manifest["tokenizer_train_split_verified"]
    assert manifest["train"]["records"] + manifest["validation"]["records"] == 11
    verify_dataset(dataset, tokenizer, manifest["vocab_size"])
    with (dataset / "train.bin").open("ab") as handle:
        handle.write(b"bad!")
    with pytest.raises(ValueError):
        verify_dataset(dataset, tokenizer, manifest["vocab_size"])


def test_scale_and_model_geometry():
    torch = pytest.importorskip("torch")
    from auro_foundry.model import AuroForCausalLM
    config = ModelConfig("tiny", 320, 64, 3, 4, 2, 128, 64, bias=True)
    model = AuroForCausalLM(config)
    assert config.estimated_parameters() == model.parameter_report()["parameters"]
    assert model.layers[0].attention.rope is model.layers[1].attention.rope
    model.eval()
    x = torch.randint(0, 320, (1, 8))
    other = x.clone()
    other[:, 4:] = (other[:, 4:] + 1) % 320
    torch.testing.assert_close(model(x).logits[:, :4], model(other).logits[:, :4])
    budget = scale_budget(preset("4.5b"), tokens_per_parameter=20, sequence=1024, microbatch=2, accumulation=4, world_size=8)
    assert budget["global_batch_tokens"] == 65536
    assert 4e9 < budget["model_parameters"] < 5e9


def test_optimizer_update_exact_resume(tmp_path):
    torch = pytest.importorskip("torch")
    from auro_foundry.training import train
    corpus = fixture_corpus(tmp_path)
    tokenizer = tmp_path / "tokenizer.json"
    report, _ = fit_tokenizer(corpus, tokenizer, vocab_size=320, validation_fraction=.2)
    dataset = tmp_path / "dataset"
    prepare_token_dataset(corpus, tokenizer, dataset, validation_fraction=.2)
    model = ModelConfig("tiny-resume", report.vocab_size, 32, 2, 4, 2, 64, 64, dropout=.1)
    cfg = TrainConfig(model=model, output_dir=str(tmp_path), run_name="full", dataset_dir=str(dataset),
                      tokenizer_path=str(tokenizer), sequence_length=16, micro_batch_size=2,
                      gradient_accumulation_steps=3, max_steps=4, warmup_steps=1,
                      checkpoint_interval=2, eval_interval=2, eval_batches=2, log_interval=1, device="cpu")
    full = train(cfg)
    assert full.tokens_seen == 4 * 3 * 2 * 16
    resumed = train(replace(cfg, run_name="resumed", resume_from=str(tmp_path / "full/step-00000002.pt")))
    assert resumed.tokens_seen == full.tokens_seen
    a = torch.load(full.final_checkpoint, weights_only=True)
    b = torch.load(resumed.final_checkpoint, weights_only=True)
    for name in a["model"]:
        torch.testing.assert_close(a["model"][name], b["model"][name], rtol=0, atol=0)
    assert a["evidence"]["history"] == b["evidence"]["history"]
    alternative = train(replace(cfg, run_name="adafactor", optimizer="adafactor"))
    assert alternative.tokens_seen == full.tokens_seen


def test_curation_quarantine(tmp_path):
    from auro_foundry.data_audit import curate_corpus
    source = tmp_path / "raw.jsonl"
    bench = tmp_path / "benchmark.jsonl"
    out = tmp_path / "curated.jsonl"
    base = " ".join(f"unique{i}" for i in range(200))
    deny = " ".join(f"benchmark{i}" for i in range(30))
    source.write_text("\n".join(json.dumps({"text": x}) for x in (
        base, base, base + " newword", deny + " extra document", "a safe and unique text", "api_key=FAKE_SECRET_VALUE_123")))
    bench.write_text(json.dumps({"text": deny}))
    receipt = curate_corpus(source, out, benchmark=bench)
    assert receipt["counts"]["retained"] == 2
    assert receipt["quarantine_reasons"] == {
        "exact_duplicate": 1, "near_duplicate": 1, "benchmark_exact_or_shared_span": 1, "secret_pattern": 1}
    assert deny not in out.read_text()

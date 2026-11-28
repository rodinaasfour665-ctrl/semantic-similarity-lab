"""Backend validation. Run: python -m pytest tests -v -s"""
import numpy as np
import pytest

from models import model_loader as ml

PAIRS = [
    ("A man is playing guitar.", "A person plays an instrument."),
    ("A woman is cooking dinner.", "A car is parked outside."),
    ("Two dogs are running.", "Two dogs run in a field."),
]


def test_scratch_loads_with_matching_vocab():
    model, vocab, _ = ml.load_scratch()
    assert len(vocab) == 8911
    assert vocab["<PAD>"] == 0 and vocab["<UNK>"] == 1
    assert model.embedding.num_embeddings == len(vocab)      # vocab matches checkpoint
    assert sum(p.numel() for p in model.parameters()) == ml.load_specs("scratch")["parameter_count"]
    assert not model.training


def test_distilbert_loads_with_matching_tokenizer():
    model, tok, cfg, _ = ml.load_distilbert()
    assert type(tok).__name__.startswith("DistilBert")
    assert len(tok) == model.encoder.config.vocab_size == 30522
    assert cfg["max_length"] == 128
    assert sum(p.numel() for p in model.parameters()) == ml.load_specs("distilbert")["parameter_count"]
    assert not model.training


@pytest.mark.parametrize("s1,s2", PAIRS)
def test_both_models_predict_numeric_in_range(s1, s2):
    out = ml.predict_pair(s1, s2)
    for key in ("scratch", "distilbert"):
        score = out[key]["score"]
        assert isinstance(score, float) and np.isfinite(score) and 0.0 <= score <= 1.0
        assert out[key]["latency_ms"] > 0
    print(f"\n{s1!r} / {s2!r} -> scratch={out['scratch']['score']:.4f} "
          f"({out['scratch']['latency_ms']:.1f} ms) distilbert={out['distilbert']['score']:.4f} "
          f"({out['distilbert']['latency_ms']:.1f} ms)")


def test_predictions_are_real_model_outputs_not_hardcoded():
    """Re-run the models on saved test rows; they must reproduce the notebook's exported scores,
    and different inputs must give different outputs."""
    df = ml.load_predictions().sample(15, random_state=0)
    for _, r in df.iterrows():
        out = ml.predict_pair(r.sentence1, r.sentence2)
        assert out["scratch"]["score"] == pytest.approx(r.scratch_score, abs=1e-3)
        assert out["distilbert"]["score"] == pytest.approx(r.distilbert_score, abs=1e-3)
    scores = {round(ml.predict_pair(*p)["distilbert"]["score"], 4) for p in PAIRS}
    assert len(scores) == len(PAIRS)


def test_unknown_words_and_long_input_do_not_crash():
    out = ml.predict_pair("zzzxqv blorp " * 60, "qwertyuiop asdfgh " * 60)
    assert 0 <= out["scratch"]["score"] <= 1 and 0 <= out["distilbert"]["score"] <= 1


def test_empty_input_rejected():
    with pytest.raises(ValueError):
        ml.predict_pair("   ", "hello")


def test_models_are_cached():
    assert ml.load_scratch() is ml.load_scratch()
    assert ml.load_distilbert() is ml.load_distilbert()


def test_evaluation_csvs():
    m, p = ml.load_metrics(), ml.load_predictions()
    assert list(m["Model"]) == ["Scratch Transformer", "DistilBERT"]
    assert {"Pearson", "Spearman", "MSE", "MAE", "Parameters"} <= set(m.columns)
    assert len(p) == 1379
    for c in ("true_score", "scratch_score", "distilbert_score"):
        assert p[c].between(0, 1).all() and p[c].notna().all()
    # metrics file must agree with predictions file
    assert np.corrcoef(p.true_score, p.distilbert_score)[0, 1] == pytest.approx(
        m.loc[m.Model == "DistilBERT", "Pearson"].iloc[0], abs=1e-6)


@pytest.mark.parametrize("key,n", [("scratch", 7), ("distilbert", 4)])
def test_history_and_specs_usable_for_charts(key, n):
    h = ml.load_history(key)
    assert list(h.columns) == ["epoch", "train_loss", "val_loss"] and len(h) == n
    assert h[["train_loss", "val_loss"]].notna().all().all()
    s = ml.load_specs(key)
    assert s["parameter_count"] > 0 and "test" in s and "validation" in s

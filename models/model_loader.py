"""Model loading, inference, and artifact/data access. No Streamlit imports.

Wraps the unchanged notebook code in model_runtime.py. Heavy objects are cached
with lru_cache: Python keeps imported modules alive across Streamlit reruns, so
each model is loaded once per server process.
"""
import json
import time
from functools import lru_cache
from pathlib import Path

import pandas as pd
import torch

from models import model_runtime as rt

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
DATA = ROOT / "data"
MODEL_DIRS = {"scratch": ARTIFACTS / "scratch_transformer", "distilbert": ARTIFACTS / "distilbert"}
MODEL_LABELS = {"scratch": "Scratch Transformer", "distilbert": "DistilBERT"}


# ---------- model loading (cached) ----------
@lru_cache(maxsize=1)
def load_scratch():
    """Return (model, vocab, device) for the Scratch Transformer."""
    return rt.load_scratch_for_inference(str(MODEL_DIRS["scratch"]))


@lru_cache(maxsize=1)
def load_distilbert():
    """Return (model, tokenizer, settings, device) for fine-tuned DistilBERT."""
    return rt.load_distilbert_for_inference(str(MODEL_DIRS["distilbert"]))


def warm_up():
    """Load both models and run one throwaway pair so first-use latency is not inflated."""
    predict_pair("A man is playing guitar.", "A person plays an instrument.")


# ---------- inference ----------
def _timed(fn):
    start = time.perf_counter()
    score = fn()
    return score, (time.perf_counter() - start) * 1000


def predict_pair(sentence1, sentence2):
    """Score a sentence pair with both models.

    Returns {"scratch": {"score": float, "latency_ms": float}, "distilbert": {...}}.
    """
    if not str(sentence1).strip() or not str(sentence2).strip():
        raise ValueError("Both sentences must be non-empty.")
    s_model, s_vocab, s_dev = load_scratch()
    d_model, d_tok, d_cfg, d_dev = load_distilbert()
    s_score, s_ms = _timed(lambda: rt.predict_scratch(sentence1, sentence2, s_model, s_vocab, s_dev))
    d_score, d_ms = _timed(lambda: rt.predict_distilbert(
        sentence1, sentence2, d_model, d_tok, d_cfg["max_length"], d_dev))
    return {
        "scratch": {"score": s_score, "latency_ms": s_ms},
        "distilbert": {"score": d_score, "latency_ms": d_ms},
    }


def device_info():
    return {"scratch": str(load_scratch()[2]), "distilbert": str(load_distilbert()[3])}


# ---------- evaluation data ----------
@lru_cache(maxsize=1)
def _metrics():
    return pd.read_csv(DATA / "dashboard_metrics.csv")


@lru_cache(maxsize=1)
def _predictions():
    return pd.read_csv(DATA / "dashboard_predictions.csv")


def load_metrics():
    """Test-set metrics, one row per model (Pearson, Spearman, MSE, MAE, params, times, latency)."""
    return _metrics().copy()


def load_predictions():
    """Test-set predictions: sentence1, sentence2, true_score, *_score, *_error."""
    return _predictions().copy()


# ---------- training history & specs ----------
def load_history(model_key):
    """Per-epoch train/val loss. Adds an 'epoch' column (1-based) when the CSV lacks one."""
    df = pd.read_csv(MODEL_DIRS[model_key] / "training_history.csv")
    if "epoch" not in df.columns:
        df.insert(0, "epoch", range(1, len(df) + 1))
    return df


def load_specs(model_key):
    """Hyperparameters, parameter count, training time, and val/test results from the notebook."""
    with open(MODEL_DIRS[model_key] / "settings_and_results.json", encoding="utf-8") as f:
        return json.load(f)

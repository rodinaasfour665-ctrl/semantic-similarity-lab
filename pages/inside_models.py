"""Architecture and training evidence for the two saved STS models."""
from html import escape
import json
from pathlib import Path

import streamlit as st

from ui import load_css


ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
MODEL_DIRS = {"Scratch Transformer": "scratch_transformer", "DistilBERT": "distilbert"}
LATENCY = "Live Latency CPU (ms/pair)"


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _load_evidence():
    # Architecture prose below is verified against models/model_runtime.py.
    # Reading metadata and histories does not import torch or run inference.
    import pandas as pd

    specs = {name: _json(ARTIFACTS / folder / "settings_and_results.json")
             for name, folder in MODEL_DIRS.items()}
    config = _json(ARTIFACTS / "distilbert/config.json")
    vocab = _json(ARTIFACTS / "scratch_transformer/vocab.json")
    tokenizer = _json(ARTIFACTS / "distilbert/tokenizer.json")
    metrics = pd.read_csv(ROOT / "data/dashboard_metrics.csv").set_index("Model")
    histories = {}
    for name, folder in MODEL_DIRS.items():
        path = ARTIFACTS / folder / "training_history.csv"
        if not path.exists():
            histories[name] = None
            continue
        history = pd.read_csv(path)
        if "epoch" not in history:
            history.insert(0, "epoch", range(1, len(history) + 1))
        if history.empty or history[["epoch", "train_loss", "val_loss"]].isna().any().any():
            raise ValueError(f"{name} has an empty or incomplete training history.")
        histories[name] = history
    return specs, config, vocab, tokenizer, metrics, histories


def _pipeline(title, description, stages, note, variant):
    # Semantic HTML flow diagrams: each connector denotes the next real stage.
    steps = "".join(f'<li><h3>{escape(label)}</h3><p>{escape(detail)}</p></li>'
                    for label, detail in stages)
    st.html(f'<article class="mc-pipeline-card {variant}"><h2>{escape(title)}</h2>'
            f'<p class="mc-lead">{escape(description)}</p>'
            f'<ol class="mc-pipeline" aria-label="{escape(title)} processing pipeline">{steps}</ol>'
            f'<p class="mc-pipeline-note">{escape(note)}</p></article>')


def _pipelines(specs, config, vocab):
    s = specs["Scratch Transformer"]
    d = specs["DistilBERT"]
    with st.container(key="mc-pipelines"):
        _pipeline("Scratch Transformer", "One shared encoder processes the two sentences independently.", [
            ("Tokenize each sentence", f"Lowercase and split on whitespace. Look up word IDs; unseen tokens become <UNK>. Truncate or pad each sentence to {s['max_len']} tokens."),
            ("Encode with shared weights", f"{len(vocab):,} × {s['d_model']} learned embeddings, scaled by √{s['d_model']}, plus sinusoidal positions. {s['num_layers']} pre-norm encoder blocks; {s['num_heads']} attention heads; {s['d_ff']}-wide GELU feed-forward layers."),
            ("Pool each sentence", f"Learned attention pooling excludes padding and produces two {s['d_model']}-dimensional vectors, u and v."),
            ("Combine the representations", f"Concatenate [u, v, |u − v|, u ⊙ v] into {4 * s['d_model']} features. The first two components retain sentence order."),
            ("Regress the similarity", f"Dropout 0.1 → Linear({4 * s['d_model']} → 128) → GELU → Dropout 0.1 → Linear(128 → 1) → sigmoid."),
        ], "Sentence interaction starts after pooling; token-level attention does not cross between the sentences.", "scratch")
        _pipeline("Fine-tuned DistilBERT", f"A cross-encoder initialized from {d['model_id']}.", [
            ("Tokenize the pair together", f"Uncased WordPiece builds [CLS] sentence A [SEP] sentence B [SEP]. The runtime truncates the combined sequence to {d['max_length']} tokens, including special tokens."),
            ("Contextualize the complete pair", f"Learned token and position embeddings feed {config['n_layers']} Transformer blocks: hidden size {config['dim']}, {config['n_heads']} attention heads and {config['hidden_dim']}-wide GELU feed-forward layers."),
            ("Read the pair representation", f"Take the final hidden state at the first [CLS] position: one {config['dim']}-dimensional representation informed by both sentences."),
            ("Apply the regression head", f"Dropout 0.2 followed by Linear({config['dim']} → 1). There is no separate sentence-pooling or cosine-similarity step."),
            ("Return the similarity", "Apply sigmoid to the regression output. Both models return a similarity value on the 0–1 scale, not a calibrated confidence probability."),
        ], "Self-attention can connect tokens across the sentence pair; the pair must be encoded jointly.", "distilbert")


def _spec_table(specs, config, vocab, tokenizer, histories):
    s, d = specs["Scratch Transformer"], specs["DistilBERT"]

    def epochs(name):
        history = histories[name]
        recorded = f"{len(history)} recorded" if history is not None else "History unavailable"
        return f"{recorded} / {specs[name]['epochs_requested']} requested"

    rows = [
        ("Initialization", "Trained from scratch", f"Pretrained {d['model_id']}; fine-tuned for STS"),
        ("Parameters", f"{s['parameter_count']:,}", f"{d['parameter_count']:,}"),
        ("Encoder layers / attention heads", f"{s['num_layers']} / {s['num_heads']}", f"{config['n_layers']} / {config['n_heads']}"),
        ("Hidden / feed-forward width", f"{s['d_model']} / {s['d_ff']}", f"{config['dim']} / {config['hidden_dim']}"),
        ("Tokenizer / vocabulary", f"Lowercase whitespace / {len(vocab):,} tokens", f"Uncased {tokenizer['model']['type']} / {len(tokenizer['model']['vocab']):,} tokens"),
        ("Runtime input limit", f"{s['max_len']} tokens per sentence", f"{d['max_length']} tokens for the complete pair"),
        ("Position encoding", "Fixed sinusoidal", f"Learned; {config['max_position_embeddings']} positions in the base config"),
        ("Pair representation", f"Learned pooling → {4 * s['d_model']}-wide concatenation", f"Final [CLS] state → {config['dim']} dimensions"),
        ("Batch size / learning rate", f"{s['batch_size']} / {s['learning_rate']:g}", f"{d['batch_size']} / {d['learning_rate']:g}"),
        ("Optimizer", s.get("optimizer", "Not recorded"), d.get("optimizer", "Not recorded in saved settings")),
        ("Epochs", epochs("Scratch Transformer"), epochs("DistilBERT")),
        ("Early-stopping patience", f"{s['patience']} epochs", f"{d['patience']} epochs"),
        ("Recorded training time", f"{s['training_time_sec']:.2f} seconds", f"{d['training_time_sec']:.2f} seconds"),
        ("Random seed", str(s["seed"]), str(d["seed"])),
    ]
    body = "".join(f'<tr><th scope="row">{escape(label)}</th><td>{escape(left)}</td><td>{escape(right)}</td></tr>'
                   for label, left, right in rows)
    st.html('<div class="mc-table-scroll" role="region" aria-label="Model specifications" tabindex="0">'
            '<table class="mc-specs"><thead><tr><th scope="col">Specification</th>'
            '<th scope="col">Scratch Transformer</th><th scope="col">DistilBERT</th></tr></thead>'
            f'<tbody>{body}</tbody></table></div>')


def _loss_chart(history, go):
    fig = go.Figure()
    for column, name, color, dash in (
        ("train_loss", "Training", "#379de0", "solid"),
        ("val_loss", "Validation", "#a38adc", "dash"),
    ):
        fig.add_trace(go.Scatter(x=history.epoch, y=history[column], name=name,
                                mode="lines+markers", line=dict(color=color, width=2, dash=dash, shape="linear"),
                                marker=dict(size=6), hovertemplate="Epoch %{x}<br>Loss %{y:.6f}<extra>%{fullData.name}</extra>"))
    best = history.loc[history.val_loss.idxmin()]
    fig.add_vline(x=int(best.epoch), line=dict(color="#b5c1d2", width=1, dash="dot"), layer="below")
    fig.update_layout(height=300, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#ffffff",
                      font=dict(family="Arial, sans-serif", color="#283348", size=13),
                      margin=dict(l=55, r=16, t=35, b=45),
                      legend=dict(orientation="h", y=1.14),
                      hoverlabel=dict(bgcolor="#ffffff", font_color="#17233b"))
    fig.update_xaxes(title="Recorded epoch", dtick=1, showgrid=False, zeroline=False, automargin=True)
    fig.update_yaxes(title="Recorded loss", rangemode="tozero", gridcolor="#e8edf5", zeroline=False, automargin=True)
    return fig


def _training(histories):
    available = [name for name, history in histories.items() if history is not None]
    if not available:
        st.info("Training histories are unavailable. The architecture and saved-run specifications remain available alongside this section.")
        return
    import plotly.graph_objects as go

    choice = st.radio("Training run", available, horizontal=True, key="mc-training-run", label_visibility="collapsed")
    history = histories[choice]
    st.plotly_chart(_loss_chart(history, go), use_container_width=True, theme=None,
                    config={"displaylogo": False, "responsive": True}, key="mc-loss-chart")
    best = history.loc[history.val_loss.idxmin()]
    st.html(f'<p class="mc-training-summary">Lowest logged validation loss: <strong>{best.val_loss:.5f}</strong>'
            f' at epoch <strong>{int(best.epoch)}</strong>. Final training loss: <strong>{history.train_loss.iloc[-1]:.5f}</strong>.</p>')
    observations = []
    for name, frame in histories.items():
        if frame is None:
            observations.append(f"{name}: training history unavailable.")
            continue
        low = frame.loc[frame.val_loss.idxmin()]
        observations.append(f"{name}: {len(frame)} logged epochs. Validation reaches its minimum at epoch {int(low.epoch)} "
                            f"({low.val_loss:.5f}); its final value is {frame.val_loss.iloc[-1]:.5f}.")
    st.html('<ul class="mc-training-notes">' + "".join(f"<li>{escape(note)}</li>" for note in observations) + "</ul>")
    st.caption("Training loss continues falling after the best validation epoch in both saved runs. This suggests limited further generalization from additional fitting; it does not establish the cause.")
    st.caption("Lines connect the original CSV observations without smoothing. The logs do not fully specify the loss objective/reduction, so compare the trends within each run.")


def _tradeoffs(specs, vocab, metrics):
    s, d = specs["Scratch Transformer"], specs["DistilBERT"]
    parameter_ratio = d["parameter_count"] / s["parameter_count"]
    latency_ratio = metrics.loc["DistilBERT", LATENCY] / metrics.loc["Scratch Transformer", LATENCY]
    mse_reduction = 100 * (1 - metrics.loc["DistilBERT", "MSE"] / metrics.loc["Scratch Transformer", "MSE"])
    unknown_example = " For example, ‘cycling’ is absent from the saved Scratch vocabulary." if "cycling" not in vocab else ""
    items = [
        ("Capacity and computation", f"DistilBERT has {parameter_ratio:.1f}× as many parameters and its recorded CPU latency is {latency_ratio:.1f}× Scratch's. "
         f"Its saved test MSE is {mse_reduction:.1f}% lower. The project therefore shows a quality–compute trade-off, not an equally sized architecture comparison."),
        ("Lexical and contextual coverage", "Scratch maps unseen whitespace tokens to the same <UNK> ID and preserves attached punctuation." + unknown_example +
         " DistilBERT's WordPiece tokenizer can split words into subwords, and its joint encoder contextualizes the pair. This comparison does not isolate pretraining from differences in size and architecture."),
        ("Order and sequence limits", f"Neither implementation guarantees identical scores after swapping sentences: Scratch concatenates ordered u and v vectors, while DistilBERT encodes an ordered pair. "
         f"Inputs beyond {s['max_len']} tokens per sentence for Scratch or {d['max_length']} combined tokens for DistilBERT are truncated. A sigmoid score is not an explanation or a confidence estimate."),
    ]
    st.html('<div class="mc-tradeoffs">' + "".join(
        f'<section><h3>{escape(title)}</h3><p>{escape(body)}</p></section>' for title, body in items) + "</div>")


def _heading(title, subtitle=None):
    st.html(f'<div class="mc-section-heading"><h2>{escape(title)}</h2>'
            + (f'<p>{escape(subtitle)}</p>' if subtitle else "") + "</div>")


def render():
    load_css("inside_models")
    with st.container(key="model-comparison"):
        try:
            specs, config, vocab, tokenizer, metrics, histories = _load_evidence()
        except (OSError, ValueError, KeyError, ImportError) as exc:
            st.error(f"Could not read the saved model evidence: {exc}")
            return
        _pipelines(specs, config, vocab)
        with st.container(key="mc-details"):
            with st.container(key="mc-specifications"):
                _heading("Model Specifications", "Architecture and recorded training settings from this project.")
                _spec_table(specs, config, vocab, tokenizer, histories)
                st.caption("Training time covers the recorded STS runs; it excludes DistilBERT's original pretraining. Run hardware and the complete training protocol are not documented in the saved settings.")
            with st.container(key="mc-training"):
                _heading("Training Behavior", "Original training and validation histories, shown one run at a time.")
                try:
                    _training(histories)
                except ImportError:
                    st.error("Plotly is required to display the saved loss curves. Install the project's requirements.")
        with st.container(key="mc-interpretation"):
            _heading("What the comparison tells us")
            _tradeoffs(specs, vocab, metrics)
        with st.expander("Sources and reproducibility notes"):
            st.markdown(
                "- **Architecture and inference:** `models/model_runtime.py` and `models/model_loader.py`.\n"
                "- **Training settings and parameter counts:** each model's `settings_and_results.json`.\n"
                "- **Tokenization and encoder configuration:** Scratch `vocab.json`; DistilBERT `tokenizer.json`, `tokenizer_config.json` and `config.json`.\n"
                "- **Learning curves:** each model's `training_history.csv`. Scratch epochs follow the CSV row order because its export has no epoch column.\n"
                "- **Quality and CPU timing comparisons:** `data/dashboard_metrics.csv`. These are saved benchmark values, not live measurements.\n"
                "- **Unavailable evidence:** the original `NLP Task3.ipynb` referenced by the runtime is not included. DistilBERT's optimizer, scheduler and full fine-tuning protocol are not recorded in its saved settings.\n"
                "- **Checkpoint selection:** DistilBERT's metadata records best epoch 2. Scratch's lowest logged validation loss is at epoch 4; its metadata does not identify the saved checkpoint's epoch."
            )

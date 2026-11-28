"""Interactive comparison of the two saved STS models."""
from html import escape
import math

import streamlit as st

from ui import load_css, load_html


# Suggestions only: every Analyze click runs the real prediction pipeline.
EXAMPLES = {
    "Similar": ("A child is riding a bicycle.", "A kid is cycling outdoors."),
    "Different": ("A woman is cooking dinner.", "A satellite is orbiting the Earth."),
    "Paraphrase": ("The meeting was cancelled.", "They called off the meeting."),
    "Tricky": ("The man is playing a guitar.", "The man is not playing a guitar."),
}
EXAMPLE_ICONS = (":material/check:", ":material/favorite_border:",
                 ":material/layers:", ":material/warning:")


def _html(section, **values):
    st.html(load_html("playground", section, **values))


def _inputs_changed():
    st.session_state.pg_inputs = (
        st.session_state.pg_sentence1, st.session_state.pg_sentence2
    )
    st.session_state.pg_result = None
    st.session_state.pg_error = None
    st.session_state.pg_example = None


def _set_pair(first, second, example=None):
    st.session_state.pg_sentence1 = first
    st.session_state.pg_sentence2 = second
    _inputs_changed()
    st.session_state.pg_example = example


def _swap():
    _set_pair(st.session_state.pg_sentence2, st.session_state.pg_sentence1)


def _clear_history():
    st.session_state.pg_history = []


def _analyze():
    first, second = st.session_state.pg_sentence1, st.session_state.pg_sentence2
    st.session_state.pg_result = None
    st.session_state.pg_error = None
    if not first.strip() or not second.strip():
        st.session_state.pg_error = "Enter both sentences before analyzing."
        return

    try:
        # Lazy import keeps missing inference dependencies from breaking other pages.
        from models.model_loader import predict_pair

        with st.spinner("Running both trained models…"):
            predictions = predict_pair(first, second)
        for name in ("scratch", "distilbert"):
            score = predictions[name]["score"]
            latency = predictions[name]["latency_ms"]
            if not (math.isfinite(score) and 0 <= score <= 1
                    and math.isfinite(latency) and latency >= 0):
                raise ValueError(f"{name} returned an invalid score or latency.")
    except Exception as exc:
        st.session_state.pg_error = (
            "Real model inference could not complete. Check the installed dependencies "
            "and the checkpoint, vocabulary, tokenizer and config files in artifacts/. "
            f"{type(exc).__name__}: {exc}"
        )
        return

    record = {
        "sentence1": first,
        "sentence2": second,
        "scratch": dict(predictions["scratch"]),
        "distilbert": dict(predictions["distilbert"]),
        "gap": abs(predictions["scratch"]["score"] - predictions["distilbert"]["score"]),
    }
    st.session_state.pg_result = record
    st.session_state.pg_history.insert(0, record)


def _render_predictions():
    result = st.session_state.pg_result
    if result is None:
        _html("ready")
        return

    cards = []
    for key, title, badge, icon, description in (
        ("scratch", "Scratch Transformer", "From scratch", "layers",
         "A custom Transformer model implemented and trained from scratch for the STS task."),
        ("distilbert", "DistilBERT", "Pretrained", "chip",
         "A pretrained DistilBERT model from Hugging Face, fine-tuned on the STS dataset."),
    ):
        prediction = result[key]
        cards.append(load_html(
            "playground", "prediction_card", model=key, title=title, badge=badge,
            icon=icon, description=description,
            score=f"{prediction['score']:.2f}",
            exact_score=repr(prediction["score"]),
            percent=f"{prediction['score'] * 100:.6f}",
            latency=f"{prediction['latency_ms']:.1f}",
            exact_latency=repr(prediction["latency_ms"]),
        ))
    st.html('<div class="pg-prediction-grid">' + "".join(cards) + "</div>")
    _html(
        "agreement", scratch=f"{result['scratch']['score']:.2f}",
        distilbert=f"{result['distilbert']['score']:.2f}",
        scratch_percent=f"{result['scratch']['score'] * 100:.6f}",
        distilbert_percent=f"{result['distilbert']['score'] * 100:.6f}",
        gap=f"{result['gap']:.2f}", exact_gap=repr(result["gap"]),
    )


def _render_history():
    with st.container(key="pg-history"):
        with st.container(key="pg-history-heading"):
            _html("history_heading")
            if st.session_state.pg_history:
                st.button("Clear History", key="pg-clear-history", icon=":material/delete:",
                          on_click=_clear_history)
        if not st.session_state.pg_history:
            _html("history_empty")
            return
        rows = []
        for index, record in enumerate(st.session_state.pg_history, 1):
            # Inputs are untrusted text, never HTML. Keep the exact submitted pair.
            rows.append(
                f'<tr><td>{index}</td><td>{escape(record["sentence1"])}</td>'
                f'<td>{escape(record["sentence2"])}</td>'
                f'<td><span class="pg-score-pill scratch">{record["scratch"]["score"]:.2f}</span></td>'
                f'<td><span class="pg-score-pill distilbert">{record["distilbert"]["score"]:.2f}</span></td>'
                f'<td class="pg-gap-cell">{record["gap"]:.2f}</td></tr>'
            )
        _html("history_table", rows="".join(rows))


def render():
    load_css("playground")
    defaults = {"pg_inputs": EXAMPLES["Similar"], "pg_example": "Similar",
                "pg_result": None, "pg_error": None, "pg_history": []}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    # Separate durable inputs survive Streamlit removing widgets on page navigation.
    for key, value in zip(("pg_sentence1", "pg_sentence2"), st.session_state.pg_inputs):
        st.session_state.setdefault(key, value)

    with st.container(key="playground"):
        
        with st.container(key="pg-workspace"):
            with st.container(key="pg-input-panel"):
                _html("input_heading")
                for index, key in enumerate(("pg_sentence1", "pg_sentence2"), 1):
                    with st.container(key=f"pg-sentence-{index}"):
                        st.text_area(f"Sentence 0{index}", key=key, height=78,
                                     placeholder="Type a sentence here…", on_change=_inputs_changed)
                        st.html(f'<p class="pg-character-count">{len(st.session_state[key])} characters</p>')
                with st.container(key="pg-tools"):
                    st.button("Swap Sentences", key="pg-swap", icon=":material/swap_horiz:",
                              on_click=_swap, use_container_width=True)
                    st.button("Clear", key="pg-clear", icon=":material/delete:",
                              on_click=_set_pair, args=("", ""), use_container_width=True)
                _html("examples_heading")
                with st.container(key="pg-examples"):
                    for (label, pair), icon in zip(EXAMPLES.items(), EXAMPLE_ICONS):
                        st.button(label, key=f"pg-example-{label.lower()}", icon=icon,
                                  type="primary" if st.session_state.pg_example == label else "secondary",
                                  on_click=_set_pair, args=(*pair, label), use_container_width=True)
                if st.button("Analyze Similarity  →", key="pg-analyze", type="primary",
                             icon=":material/play_arrow:", use_container_width=True):
                    _analyze()
                if st.session_state.pg_error:
                    st.error(st.session_state.pg_error)
            with st.container(key="pg-results-panel"):
                _html("results_heading")
                _render_predictions()
        _render_history()

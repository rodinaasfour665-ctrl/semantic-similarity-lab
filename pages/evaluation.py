"""Evaluation dashboard backed exclusively by the saved STS-B test results."""
from html import escape
from pathlib import Path

import streamlit as st

from ui import load_css


DATA = Path(__file__).resolve().parent.parent / "data"
MODELS = {"Scratch Transformer": "scratch", "DistilBERT": "distilbert"}
COLORS = {"Scratch Transformer": "#379de0", "DistilBERT": "#a38adc"}
LATENCY = "Live Latency CPU (ms/pair)"
DISPLAY_COLUMNS = {
    "pair_id": "Pair #", "sentence1": "Sentence 1", "sentence2": "Sentence 2",
    "true_score": "True Score", "scratch_score": "Scratch Prediction",
    "distilbert_score": "DistilBERT Prediction", "scratch_error": "Scratch Error",
    "distilbert_error": "DistilBERT Error",
}


def _load_results():
    # Reading saved CSVs must not import the inference backend or require torch.
    import pandas as pd

    metrics = pd.read_csv(DATA / "dashboard_metrics.csv").set_index("Model")
    predictions = pd.read_csv(DATA / "dashboard_predictions.csv")
    metric_columns = ["Pearson", "Spearman", "MSE", LATENCY]
    required = list(DISPLAY_COLUMNS)[1:]
    if not set(MODELS).issubset(metrics.index) or not set(required).issubset(predictions.columns):
        raise ValueError("The saved results do not contain both models and all required prediction columns.")
    metrics = metrics.loc[list(MODELS), metric_columns]
    if predictions.empty or metrics.isna().any().any() or predictions[required].isna().any().any():
        raise ValueError("The saved evaluation results are empty or contain missing values.")
    for column in required[2:]:
        if not predictions[column].between(0, 1).all():
            raise ValueError(f"Saved {column} values must be between 0 and 1.")
    # Verify that the exported error columns really are absolute prediction errors.
    for key in MODELS.values():
        errors = (predictions[f"{key}_score"] - predictions.true_score).abs()
        if not (errors - predictions[f"{key}_error"]).abs().le(1e-6).all():
            raise ValueError(f"Saved {key} errors disagree with its predictions.")
    predictions.insert(0, "pair_id", range(1, len(predictions) + 1))
    return metrics, predictions


def _filter_pairs(predictions, view, query, error_model):
    rows = predictions.copy()
    if query.strip():
        query = query.strip()
        rows = rows.loc[
            rows.sentence1.str.contains(query, case=False, regex=False)
            | rows.sentence2.str.contains(query, case=False, regex=False)
        ]
    if view == "Low Similarity":
        rows = rows.loc[rows.true_score <= .25]
    elif view == "High Similarity":
        rows = rows.loc[rows.true_score >= .75]
    elif view == "Largest Errors":
        error = (rows[["scratch_error", "distilbert_error"]].max(axis=1)
                 if error_model == "Either model" else rows[f"{MODELS[error_model]}_error"])
        rows = rows.loc[error.sort_values(ascending=False, kind="stable").index]
    return rows[list(DISPLAY_COLUMNS)]


def _metric_cards(metrics):
    cards = []
    for column, title, description in (
        ("Pearson", "Pearson Correlation", "Linear agreement with human scores."),
        ("Spearman", "Spearman Correlation", "Ranking agreement with human scores."),
        ("MSE", "Mean Squared Error", "Average squared error; lower is better."),
        (LATENCY, "Average Inference Latency", "Saved CPU benchmark, milliseconds per pair."),
    ):
        values = []
        for model, key in MODELS.items():
            value = metrics.loc[model, column]
            formatted = f"{value:.2f} ms" if column == LATENCY else f"{value:.4f}"
            values.append(f'<div class="ev-metric-value {key}"><span>{model}</span><strong>{formatted}</strong></div>')
        cards.append(f'<article class="ev-metric-card"><h2>{title}</h2>{"".join(values)}<p>{description}</p></article>')
    st.html('<div class="ev-metrics">' + "".join(cards) + "</div>")


def _chart_style(fig, height=330):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#ffffff",
        font=dict(family="Arial, sans-serif", size=13, color="#283348"),
        margin=dict(l=12, r=18, t=46, b=12),
        legend=dict(orientation="h", x=0, y=1.16, font=dict(size=12)),
        hoverlabel=dict(bgcolor="#ffffff", font_color="#17233b"),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="#cbd4e2", automargin=True)
    fig.update_yaxes(gridcolor="#e8edf5", zeroline=False, linecolor="#cbd4e2", automargin=True)
    return fig


def _correlation_chart(metrics, go):
    fig = go.Figure()
    for measure, color in (("Pearson", "#379de0"), ("Spearman", "#a99ae6")):
        fig.add_trace(go.Bar(
            name=measure, x=list(MODELS), y=metrics[measure], marker_color=color,
            text=[f"{value:.4f}" for value in metrics[measure]], textposition="outside",
            cliponaxis=False, hovertemplate="%{x}<br>" + measure + ": %{y:.4f}<extra></extra>",
        ))
    fig.update_layout(barmode="group", bargap=.32, bargroupgap=.08)
    fig.update_yaxes(title="Correlation", range=[0, 1], dtick=.2)
    return _chart_style(fig)


def _scatter_chart(predictions, selection, go):
    fig = go.Figure()
    for model, key in MODELS.items():
        if selection != "Both models" and selection != model:
            continue
        fig.add_trace(go.Scattergl(
            name=model, x=predictions.true_score, y=predictions[f"{key}_score"], mode="markers",
            marker=dict(size=6, color=COLORS[model], opacity=.5),
            customdata=predictions[["pair_id", f"{key}_error"]].to_numpy(),
            hovertemplate=("Pair #%{customdata[0]:.0f}<br>True: %{x:.3f}<br>Predicted: %{y:.3f}"
                           "<br>Absolute error: %{customdata[1]:.3f}<extra>%{fullData.name}</extra>"),
        ))
    fig.add_shape(type="line", x0=0, x1=1, y0=0, y1=1,
                  line=dict(color="#96a5bd", dash="dash", width=1.5), layer="below")
    fig.update_xaxes(title="True similarity", range=[0, 1], dtick=.2, showgrid=True, gridcolor="#e8edf5")
    fig.update_yaxes(title="Predicted similarity", range=[0, 1], dtick=.2)
    fig = _chart_style(fig, height=290)
    fig.update_xaxes(showgrid=True)
    return fig


def _insights(metrics, predictions):
    correlation_best = metrics.Pearson.idxmax()
    mse_best = metrics.MSE.idxmin()
    mse_other = next(model for model in MODELS if model != mse_best)
    faster, slower = metrics[LATENCY].idxmin(), metrics[LATENCY].idxmax()
    wins = {model: int((predictions[f"{key}_error"] < predictions[f"{other}_error"]).sum())
            for model, key in MODELS.items() for other in MODELS.values() if other != key}
    closer = max(wins, key=wins.get)
    facts = [
        f"{correlation_best} has the highest Pearson correlation ({metrics.loc[correlation_best, 'Pearson']:.4f}) "
        f"and a Spearman correlation of {metrics.loc[correlation_best, 'Spearman']:.4f}.",
        f"{mse_best} has lower MSE ({metrics.loc[mse_best, 'MSE']:.4f}) "
        f"than {mse_other} ({metrics.loc[mse_other, 'MSE']:.4f}).",
        f"{closer} is closer to the human score on {wins[closer]:,} of {len(predictions):,} pairs "
        f"({wins[closer] / len(predictions):.1%}); ties are not counted as wins.",
        f"The saved CPU benchmark records {metrics.loc[faster, LATENCY]:.2f} ms/pair for {faster} "
        f"and {metrics.loc[slower, LATENCY]:.2f} ms/pair for {slower}.",
    ]
    st.html('<ul class="ev-insights">' + "".join(f"<li>{escape(fact)}</li>" for fact in facts) + "</ul>")


def _section(title, subtitle):
    st.html(f'<div class="ev-section-heading"><h2>{title}</h2><p>{subtitle}</p></div>')


def render():
    load_css("evaluation")
    with st.container(key="evaluation"):
        try:
            import plotly.graph_objects as go

            metrics, predictions = _load_results()
        except (ImportError, OSError, ValueError, KeyError) as exc:
            st.error(f"Could not load the saved evaluation results: {exc}")
            return

        st.html(f'<div class="ev-dataset"><span>Dataset: <strong>STS-B Test</strong></span>'
                f'<span class="ev-count">{len(predictions):,} pairs</span></div>')
        _metric_cards(metrics)

        with st.container(key="ev-charts"):
            with st.container(key="ev-correlations"):
                _section("Correlation Comparison", "Pearson and Spearman correlation on the full STS-B test set.")
                st.plotly_chart(_correlation_chart(metrics, go), use_container_width=True,
                                theme=None, config={"displaylogo": False}, key="ev-correlation-chart")
            with st.container(key="ev-scatter"):
                _section("Predicted vs. True Scores", "All saved test predictions; the dashed line indicates a perfect prediction.")
                selection = st.selectbox("Show predictions", ["Both models", *MODELS], key="ev-scatter-model")
                st.plotly_chart(_scatter_chart(predictions, selection, go), use_container_width=True,
                                theme=None, config={"displaylogo": False}, key="ev-scatter-chart")

        with st.container(key="ev-bottom"):
            with st.container(key="ev-explorer"):
                _section("Error Explorer", "Inspect sentence pairs, human scores, predictions and absolute errors.")
                view = st.radio("View pairs", ["All Pairs", "Largest Errors", "Low Similarity", "High Similarity"],
                                horizontal=True, label_visibility="collapsed", key="ev-view")
                with st.container(key="ev-filters"):
                    query = st.text_input("Search sentences", placeholder="Search either sentence…", key="ev-query")
                    error_model = st.selectbox("Rank errors by", ["Either model", *MODELS], key="ev-error-model",
                                               disabled=view != "Largest Errors")
                rows = _filter_pairs(predictions, view, query, error_model)
                explanation = {"All Pairs": "Original test-set order.",
                               "Largest Errors": f"Largest absolute errors first ({error_model.lower()}).",
                               "Low Similarity": "True similarity ≤ 0.25.",
                               "High Similarity": "True similarity ≥ 0.75."}[view]
                st.caption(f"{len(rows):,} of {len(predictions):,} pairs. {explanation} Filters affect the table and CSV only.")
                if rows.empty:
                    st.info("No pairs match these filters. Try another view or search term.")
                else:
                    display = rows.rename(columns=DISPLAY_COLUMNS)
                    styled = display.style.set_properties(**{"background-color": "#ffffff", "color": "#17233b"})
                    st.dataframe(styled, hide_index=True, use_container_width=True, height=350,
                                 column_config={
                                     "Pair #": st.column_config.NumberColumn(width="small", format="%d"),
                                     "Sentence 1": st.column_config.TextColumn(width="large"),
                                     "Sentence 2": st.column_config.TextColumn(width="large"),
                                     **{DISPLAY_COLUMNS[column]: st.column_config.NumberColumn(format="%.3f", width="small")
                                        for column in list(DISPLAY_COLUMNS)[3:]},
                                 })
            with st.container(key="ev-insights"):
                _section("Evaluation Insights", "Based on the complete saved test set.")
                _insights(metrics, predictions)
                st.caption("Latency is the saved CPU benchmark, not a measurement on your current device. All similarity scores use the 0–1 scale.")
                st.download_button("Export Results CSV", data=rows.to_csv(index=False).encode("utf-8-sig"),
                                   file_name="sts_lab_evaluation_filtered.csv", mime="text/csv",
                                   use_container_width=True, type="primary", disabled=rows.empty, key="ev-export")
                st.caption(f"Exports all {len(rows):,} matching pairs with full-precision scores and errors.")

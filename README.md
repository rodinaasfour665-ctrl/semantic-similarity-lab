# Semantic Similarity Lab

**From custom attention to pretrained language models — a practical comparison of semantic textual similarity.**

Semantic Similarity Lab is an interactive NLP application and model benchmarking dashboard built with PyTorch and Streamlit. It compares a Transformer encoder implemented from scratch with a fine-tuned DistilBERT cross-encoder on Semantic Textual Similarity (STS), examining the trade-offs between predictive quality, model size and inference speed.

Given two English sentences, both models predict a continuous similarity score between 0 and 1. The application combines live inference with saved evaluation results, architecture explanations and training curves to make the comparison accessible and reproducible at the inference level.


## Live Demo

[![Streamlit App](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://semantic-similarity-lab-rod.streamlit.app/)

Explore the interactive Semantic Similarity Lab, compare both Transformer models in real time, and visualize their evaluation results.

**[Launch the Application](https://semantic-similarity-lab-rod.streamlit.app/)**


## Features

| Page | What you can explore |
| --- | --- |
| Home | Task overview and introduction to both models |
| AI Playground | Custom sentence pairs, example inputs, side-by-side scores, live latency, model agreement and session history |
| Evaluation | Pearson and Spearman correlations, regression errors, predicted-versus-true plots, searchable error analysis and CSV export |
| Inside the Models | Architecture pipelines, hyperparameters, training and validation curves, and performance trade-offs |

## Model architectures

### Scratch Transformer — shared sentence encoder

A compact Transformer implemented using basic PyTorch layers and custom attention operations, without pretrained weights during the original training run.

```mermaid
flowchart TD
    A[Sentence A] --> C[Shared Transformer encoder]
    B[Sentence B] --> C
    C --> D[Attention pooling: u and v]
    D --> E[Pair feature concatenation]
    E --> F[Regression head + sigmoid]
    F --> G[Similarity score]
```

The encoder uses word-level tokenization, learned token embeddings, sinusoidal positional encoding, custom scaled dot-product multi-head self-attention, padding masks, feed-forward networks, residual connections and layer normalization. Each sentence is encoded independently with shared weights. Learned attention pooling produces two sentence vectors, `u` and `v`, which are combined as `[u, v, |u-v|, u*v]` before regression. The implementation uses **Pre-Norm** encoder blocks.

### Fine-tuned DistilBERT — cross-encoder

The pretrained `distilbert-base-uncased` backbone processes the two sentences jointly, allowing token-level interactions across the pair. The first-token contextual representation is passed through dropout and a linear regression head with sigmoid activation to predict a similarity score.

| Configuration | Scratch Transformer | DistilBERT |
| --- | ---: | ---: |
| Encoder layers | 2 | 6 |
| Hidden dimension | 64 | 768 |
| Attention heads | 4 | 12 |
| Feed-forward dimension | 128 | 3,072 |
| Maximum input length | 40 per sentence | 128 per pair |
| Learning rate | 0.001 | 0.00002 |
| Batch size | 64 | 8 |
| Random seed | 42 | 42 |
| Parameters | 670,338 | 66,363,649 |

## Dataset and evaluation

The project uses the Semantic Textual Similarity Benchmark (STS-B), a collection of sentence pairs annotated for semantic similarity. The exported test set contains **1,379 sentence pairs** with human similarity scores normalized to the 0–1 scale (from the benchmark's original 0–5 scale). Both models are compared on the same exported examples.

Benchmark reference: [Semantic Textual Similarity Benchmark](https://ixa2.si.ehu.eus/stswiki/index.php/STSbenchmark) — Cer et al., *SemEval-2017 Task 1: Semantic Textual Similarity — Multilingual and Cross-lingual Focused Evaluation* ([paper](https://aclanthology.org/S17-2001/)). The exact dataset distribution and its license are not documented in the supplied repository; confirm redistribution permissions before publishing dataset files.

### Recorded test results

| Metric | Scratch Transformer | DistilBERT | Better recorded result |
| --- | ---: | ---: | --- |
| Pearson correlation ↑ | 0.4144 | **0.8275** | DistilBERT |
| Spearman correlation ↑ | 0.4038 | **0.8183** | DistilBERT |
| MSE ↓ | 0.07906 | **0.02970** | DistilBERT |
| MAE ↓ | 0.23168 | **0.12930** | DistilBERT |
| Parameters ↓ | **670,338** | 66,363,649 | Scratch |
| Recorded STS training time (s) ↓ | **113.37** | 7,833.90 | Scratch |
| Recorded CPU latency (ms/pair) ↓ | **3.19** | 50.83 | Scratch |

Source: [`data/dashboard_metrics.csv`](data/dashboard_metrics.csv). Higher correlation and lower error indicate better predictive quality. Timings are measurements from the latest supplied training and evaluation exports, not guarantees of performance on other hardware. Training hardware was not recorded, so training times should not be interpreted as a controlled speed comparison. The DistilBERT training time excludes original pretraining.

### Key findings and limitations

- DistilBERT achieves stronger agreement with human similarity judgments, consistent with the benefit of pretrained language representations and joint sentence encoding.
- The scratch model is substantially smaller and has lower recorded CPU latency, illustrating the efficiency trade-off of a compact architecture.
- The comparison does not isolate pretraining alone: model capacity, tokenization and sentence interaction strategies also differ.
- The original training notebook, complete training protocol and precise benchmark hardware are not included in this application repository. The recorded metrics describe the Pre-Norm scratch model, not a separately modified Post-Norm version.

## Technology stack

Python · PyTorch · Hugging Face Transformers · Streamlit · Plotly · pandas · NumPy · HTML/CSS · pytest · Git LFS

## Getting started

### Prerequisites

Install Python (3.10 or 3.11 recommended), Git and [Git LFS](https://git-lfs.com/). Use a terminal in the repository root after cloning or extracting the project.

```bash
git lfs install
git lfs pull
```

For a downloaded ZIP without Git metadata, obtain the real checkpoint files separately and place them at the paths below. The tiny LFS pointer files are not usable model weights.

Create a virtual environment and install dependencies:

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Model artifacts

The application expects the following actual checkpoints and their matching configuration/tokenizer files:

```text
artifacts/scratch_transformer/scratch_transformer_sts.pt
artifacts/distilbert/distilbert_sts_best.pt
```

The scratch checkpoint is approximately 2.7 MB and DistilBERT approximately 265.5 MB. Both are tracked via Git LFS (`.gitattributes`). If LFS retrieval fails, request the original checkpoints from the project maintainers. With all artifacts available, models can load locally without downloading a pretrained backbone at runtime. CUDA is selected when available; otherwise inference uses CPU.

### Launch the application

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser. No model retraining is performed by the app.

### Run backend tests

```bash
python -m pytest tests -v -s
```

Tests cover model loading, vocabulary/tokenizer compatibility, prediction ranges and consistency with saved predictions. Real checkpoints are required for model-dependent tests.

## Repository structure

```text
.
├── app.py                    # Streamlit entry point and navigation
├── ui.py                     # Shared UI utilities
├── pages/                    # Home, playground, evaluation, model insights
├── models/
│   ├── model_runtime.py      # Model architectures and inference
│   └── model_loader.py       # Cached loading, timing and data access
├── artifacts/
│   ├── scratch_transformer/  # Checkpoint, vocabulary, settings, history
│   └── distilbert/           # Checkpoint, tokenizer, config, settings, history
├── data/                     # Saved benchmark metrics and test predictions
├── assets/                   # Custom HTML and CSS
├── tests/                    # Backend validation
├── .gitattributes            # Git LFS configuration
├── requirements.txt          # Python dependencies
└── README.md
```

## References

- Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- Sanh et al. (2019), [DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter](https://arxiv.org/abs/1910.01108).
- Cer et al. (2017), [SemEval-2017 Task 1: Semantic Textual Similarity](https://aclanthology.org/S17-2001/).
- Hugging Face, [DistilBERT base uncased model](https://huggingface.co/distilbert/distilbert-base-uncased).

---

An educational NLP project exploring the practical trade-offs between training a Transformer from scratch and fine-tuning a pretrained language model.

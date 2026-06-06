# Graph Neural Networks for Node Classification

Comparing GNNs (GCN, GAT, GraphSAGE) against a feature-only baseline for **node
classification** on the **PubMed-Diabetes** citation network, plus
**explainability** of the predictions. See [`REPORT.md`](REPORT.md) for the full
write-up and results.

## What's inside

```
src/
  config.py        shared defaults (hyperparameters, splits, grids)
  prepare_data.py  download + preprocess PubMed-Diabetes -> processed tensors
  data.py          load the processed graph (and the low-label Planetoid split)
  models.py        MLP (baseline), GCN, GAT, GraphSAGE
  trainer.py       Lightning module (multiclass accuracy + macro-F1)
  datamodule.py    serves the single transductive graph
  training_utils.py train one model / evaluate it
  train.py         train a single model (CLI)
  experiments.py   compare all models over seeds -> results/
  tuning.py        hyperparameter grid search + sensitivity heatmap
  figures.py       confusion matrix, per-class F1, t-SNE
  explain.py       GNNExplainer: subgraph + feature importance + fidelity
notebooks/prepare_data/   original data-prep notebooks (Marcin)
results/         saved metrics      figures/   generated plots
```

## Installation

Requires Python 3.12.

```bash
pip install poetry==2.4.1
poetry install
pre-commit install      # optional, for the configured hooks
```

## Usage

```bash
# 1. Prepare the data (downloads PubMed-Diabetes, writes processed tensors)
poetry run python -m src.prepare_data

# 2. Train a single model
poetry run python -m src.train --model gcn          # mlp | gcn | gat | sage

# 3. Compare all models over seeds (writes results/)
poetry run python -m src.experiments --dataset processed    # 70/15/15 split
poetry run python -m src.experiments --dataset planetoid    # standard 60-train split

# 4. Hyperparameter search + figures + explanations
poetry run python -m src.tuning   --model gcn --dataset planetoid
poetry run python -m src.figures  --model sage --dataset processed
poetry run python -m src.explain  --dataset processed

# ...or regenerate everything at once:
bash reproduce.sh
```

## Dataset

**PubMed-Diabetes** (LINQS): 19,717 publications (nodes), 44,338 citations
(edges), 500 TF-IDF features per node, 3 classes (Diabetes Mellitus
Experimental / Type 1 / Type 2). Two evaluation regimes are used: a label-rich
70/15/15 split and the standard low-label public split (60 training nodes).

## Headline result

With many labels a feature-only baseline is already strong and GNNs add little
(GraphSAGE best, ~0.87). With few labels every GNN beats the baseline and GCN
leads by ~6 points (0.77 vs 0.71). High graph homophily (0.80) explains why.

## Authors

Marcin Seliga, Ewa Tużnik — course project (ZMUM).

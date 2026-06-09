#!/usr/bin/env bash
# Regenerate the whole project from scratch: data, results, and figures.
set -euo pipefail

echo "== Prepare data (download + preprocess PubMed-Diabetes) =="
poetry run python -m src.prepare_data

echo "== Experiments: Setup A (70/15/15) and Setup B (low-label) =="
poetry run python -m src.experiments --dataset processed
# poetry run python -m src.experiments --dataset planetoid

echo "== Class-weighted baseline (GCN, Setup A) =="
poetry run python -m src.experiments --dataset processed --models gcn --class-weights

echo "== Hyperparameter search (+ sensitivity heatmap) =="
# poetry run python -m src.tuning --model gcn --dataset planetoid

echo "== Depth study (1..4 conv layers) =="
# poetry run python -m src.depth_study --model gcn --dataset planetoid

echo "== Figures: confusion matrix, per-class F1, t-SNE =="
poetry run python -m src.figures --model sage --dataset processed

echo "== Explanations: feature-driven (processed) and graph-driven (planetoid) =="
poetry run python -m src.explain --dataset processed
# poetry run python -m src.explain --dataset planetoid

echo "Done. See results/ and figures/."

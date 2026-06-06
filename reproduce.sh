#!/usr/bin/env bash
# Regenerate all experiment results and figures from scratch.
# Assumes the processed data exists (run notebooks/prepare_data/ 01 and 02 first).
set -euo pipefail

echo "== Setup A: full split (70/15/15) =="
poetry run python -m src.experiments --dataset processed

echo "== Setup B: low-label public split (60 train) =="
poetry run python -m src.experiments --dataset planetoid

echo "== Figures: confusion matrix, per-class F1, t-SNE =="
poetry run python -m src.figures --model sage --dataset processed

echo "== Explanations: feature-driven (processed) and graph-driven (planetoid) =="
poetry run python -m src.explain --dataset processed
poetry run python -m src.explain --dataset planetoid

echo "Done. See results/ and figures/."

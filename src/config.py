"""Central configuration: default hyperparameters, splits, and search grids.

Keeping these in one place means the training scripts, experiment runner, and
tuning all share the same defaults instead of repeating literals. Override them
per-run via the scripts' command-line flags.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainConfig:
    """Default training hyperparameters (shared by all models)."""

    hidden: int = 64
    dropout: float = 0.5
    lr: float = 0.01
    weight_decay: float = 5e-4
    epochs: int = 200
    patience: int = 40


TRAIN = TrainConfig()

# Models available to the scripts, in a sensible default order
# ("mlp" is the graph-free baseline; the rest are GNNs).
DEFAULT_MODELS = ["mlp", "gcn", "gat", "sage"]

# Seeds used to report mean +/- std.
SEEDS = [0, 1, 2]

# Hyperparameter search grid (used by src.tuning).
HIDDEN_GRID = [8, 16, 32, 64, 128]
DROPOUT_GRID = [0.1, 0.2, 0.3, 0.5]
LAYERS_GRID = [1, 2, 3, 4]


@dataclass(frozen=True)
class ExplainConfig:
    """Defaults for the explainability evaluation."""

    epochs: int = 200  # GNNExplainer optimisation steps
    n_eval_nodes: int = 20  # nodes used to average fidelity/sparsity
    edge_threshold: float = 0.1  # mask value above which an edge counts as "important"


EXPLAIN = ExplainConfig()

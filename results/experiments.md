# Experiment results — PubMed node classification

Test-set metrics, mean ± std over 3 seeds (0, 1, 2). 2-layer models, hidden
size 64, AdamW (lr 0.01, weight decay 5e-4), early stopping on validation loss.

## Setup A — Marcin's split (70 / 15 / 15)

13,801 train / 2,958 val / 2,958 test nodes.

| Model | Accuracy | Macro-F1 |
|-------|----------|----------|
| MLP (baseline, no graph) | 0.8595 ± 0.0017 | 0.8588 ± 0.0020 |
| GCN  | 0.8472 ± 0.0019 | 0.8397 ± 0.0020 |
| GAT  | 0.8354 ± 0.0051 | 0.8273 ± 0.0052 |
| GraphSAGE | **0.8704 ± 0.0016** | **0.8674 ± 0.0016** |

**Takeaway:** with this many labelled nodes the feature-only baseline is very
strong (PubMed's TF-IDF features are highly informative), so the graph adds
little — GCN/GAT do not beat the MLP, and only GraphSAGE edges ahead. This
motivates also evaluating the low-label regime below, where the graph matters
more (cf. Kipf & Welling, 2017).

## Setup B — standard Planetoid public split (low-label)

60 train / 500 val / 1000 test nodes.

| Model | Accuracy | Macro-F1 |
|-------|----------|----------|
| MLP (baseline, no graph) | 0.7087 ± 0.0045 | 0.7082 ± 0.0058 |
| GCN  | **0.7673 ± 0.0034** | **0.7653 ± 0.0034** |
| GAT  | 0.7470 ± 0.0086 | 0.7458 ± 0.0085 |
| GraphSAGE | 0.7457 ± 0.0026 | 0.7457 ± 0.0025 |

**Takeaway:** with few labels every GNN beats the baseline (GCN by ~6 points).
The graph is decisive when labelled data is scarce.

## Graph property

Edge homophily = **0.80** (≈80% of citations link papers of the same class),
which explains why message-passing helps.

## Combined conclusion

Many labels → features suffice, graph adds little (Setup A). Few labels → graph
is decisive (Setup B).

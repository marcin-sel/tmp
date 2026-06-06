# Graph Neural Networks for Node Classification on the PubMed-Diabetes Citation Network

**Course:** ZMUM (Advanced Machine Learning Methods)
**Authors:** Marcin Seliga, Ewa Tużnik

> Status: living document — updated as the project progresses. Sections marked
> *(in progress)* are not yet complete.

---

## Abstract

We study Graph Neural Networks (GNNs) for node classification on the
PubMed-Diabetes citation network, where each publication must be assigned one of
three diabetes-related topics. We compare a graph-free baseline (an MLP) with
three GNNs — GCN, GAT, and GraphSAGE — under two labelling regimes, and we use
`GNNExplainer` to interpret the predictions. Our central finding is that the
usefulness of the graph depends on label availability: with abundant labels
(70/15/15 split) the feature-only baseline is already strong (0.86 accuracy) and
GNNs add little (GraphSAGE best, 0.87), whereas with few labels (the standard
60-node split) every GNN beats the baseline and GCN leads by ~6 points (0.77 vs
0.71). A high edge homophily (0.80) explains why message passing helps, and the
explanations are consistent with the metrics — feature-driven when labels are
abundant and graph-driven when they are scarce — as well as medically plausible.

## 1. Introduction

This project studies **Graph Neural Networks (GNNs)** for **node
classification** on a citation network. Each node is a scientific publication
and each edge is a citation; the task is to predict the topic (class) of every
publication. We compare several GNN architectures against a graph-free baseline
to quantify how much the citation structure contributes, and we apply
**explainability** methods to understand *which* nodes, edges, and features drive
a model's decisions.

The work follows the experimental tradition of Kipf & Welling (2017), who
introduced the Graph Convolutional Network and evaluated it on citation
networks including PubMed.

## 2. Dataset

We use the **PubMed-Diabetes** citation network (LINQS). Publications related to
diabetes are connected by citation links, and each publication is described by a
TF-IDF feature vector over a fixed medical vocabulary.

| Property | Value |
|----------|-------|
| Nodes (publications) | 19,717 |
| Edges (citations) | 44,338 |
| Features per node (TF-IDF) | 500 |
| Classes | 3 |

The three classes are: *Diabetes Mellitus, Experimental* (4,103 nodes),
*Diabetes Mellitus Type 1* (7,875), and *Diabetes Mellitus Type 2* (7,739).

**Preprocessing.** Raw LINQS files are parsed into node features, labels, and an
edge list, then stored as PyTorch Geometric tensors. We use a **stratified
70 / 15 / 15** train/validation/test split (13,801 / 2,958 / 2,958 nodes),
preserving class proportions. (Data preparation: M. Seliga.)

## 3. Methods

### 3.1 Models

We evaluate one graph-free baseline and three GNN architectures, all as compact
2-layer networks with a hidden size of 64:

- **MLP (baseline)** — a multilayer perceptron that classifies each node from
  its features alone, ignoring the graph. It measures how far features-only can
  go and provides the reference point for "does the graph help?".
- **GCN** — Graph Convolutional Network (Kipf & Welling, 2017).
- **GAT** — Graph Attention Network, which learns to weight neighbours
  (8 attention heads in the first layer).
- **GraphSAGE** — combines a node's own representation with an aggregate of its
  neighbours (mean aggregator).

### 3.2 Training setup

All models share the same training pipeline (PyTorch Lightning):

- Optimizer **AdamW**, learning rate 0.01, weight decay 5e-4.
- Loss: cross-entropy on the training nodes only (transductive setting).
- Dropout 0.5 (0.6 for GAT).
- Learning-rate scheduling (`ReduceLROnPlateau`) and **early stopping** on the
  validation loss.
- Each configuration is repeated over **3 random seeds**; we report the mean and
  standard deviation.

### 3.3 Evaluation metrics

- **Accuracy** — overall fraction of correctly classified test nodes.
- **Macro-F1** — F1 averaged equally across classes, which is more robust to
  class imbalance.

## 4. Experiments and Results

### 4.1 Setup A — full split (70 / 15 / 15)

Test-set performance, mean ± standard deviation over 3 seeds:

| Model | Accuracy | Macro-F1 |
|-------|----------|----------|
| MLP (baseline, no graph) | 0.8595 ± 0.0017 | 0.8588 ± 0.0020 |
| GCN  | 0.8472 ± 0.0019 | 0.8397 ± 0.0020 |
| GAT  | 0.8354 ± 0.0051 | 0.8273 ± 0.0052 |
| GraphSAGE | **0.8704 ± 0.0016** | **0.8674 ± 0.0016** |

**Discussion.** With 70% of the nodes labelled for training, the feature-only
baseline is already very strong (≈0.86), because PubMed's TF-IDF features are
highly informative. In this label-rich regime the graph adds little: GCN and GAT
do **not** outperform the MLP, and only GraphSAGE pulls slightly ahead. This is
consistent with the well-known observation that the value of the graph depends
on how much labelled data is available.

### 4.2 Setup B — low-label regime (standard public split)

We repeat the comparison using the standard Planetoid public split of PubMed —
only **60 training nodes** (vs 13,801 in Setup A), with 500 validation and 1,000
test nodes. This is the low-label regime used by Kipf & Welling (2017).

| Model | Accuracy | Macro-F1 |
|-------|----------|----------|
| MLP (baseline, no graph) | 0.7087 ± 0.0045 | 0.7082 ± 0.0058 |
| GCN  | **0.7673 ± 0.0034** | **0.7653 ± 0.0034** |
| GAT  | 0.7470 ± 0.0086 | 0.7458 ± 0.0085 |
| GraphSAGE | 0.7457 ± 0.0026 | 0.7457 ± 0.0025 |

**Discussion.** With only 60 labelled nodes the picture reverses: **every GNN
beats the baseline**, and GCN leads by ~6 percentage points (0.767 vs 0.709).
When labels are scarce, the model cannot learn enough from features alone and the
citation structure becomes essential — message passing lets each node borrow
evidence from its neighbours.

**Comparison with the literature.** This low-label setting is exactly the one
used by Kipf & Welling (2017), who report ≈0.790 accuracy for GCN on PubMed. Our
GCN reaches 0.767 ± 0.003 with a compact 2-layer model and no dataset-specific
tuning, which is in line with their result. GAT performs on par with GCN here
(0.747); GAT is more sensitive to its hyperparameters and is commonly reported as
roughly comparable to GCN on PubMed rather than clearly better.

### 4.3 Why the graph helps: homophily

The PubMed graph has an **edge homophily of 0.80**: ~80% of citations connect
two papers of the *same* class. This high homophily is precisely the condition
under which message-passing GNNs are expected to help — a node's neighbours
genuinely carry information about its own label.

### 4.4 The combined story

The two regimes together give the key takeaway of this project:

> **With many labels, informative features are enough and the graph adds little
> (Setup A). With few labels, the graph is decisive (Setup B).**

Additional diagnostics below.

![t-SNE of GraphSAGE embeddings, coloured by class](figures/tsne_sage_processed.png)

*Figure 1. t-SNE of the learned node embeddings (GraphSAGE, Setup A). The three
topics form largely separated clusters.*

![Confusion matrix](figures/confusion_sage_processed.png)

*Figure 2. Confusion matrix on the test set. The main confusion is between
Type 1 and Type 2 diabetes; the "Experimental" class is separated most cleanly.*

### 4.5 Hyperparameter sensitivity

We grid-searched the GCN's hidden size ({16, 32, 64, 128}) and dropout
({0.3, 0.5, 0.7}) on the low-label split, selecting by **validation** accuracy.
The best configuration (hidden 32, dropout 0.7) reached **0.772** test accuracy,
a small gain over the default (hidden 64, dropout 0.5; 0.766). Validation
accuracy stayed within a narrow band (≈0.76–0.78) across the whole grid, so the
model is **not very sensitive** to these choices.

![Hyperparameter sensitivity heatmap](figures/tuning_gcn_planetoid.png)

*Figure 3. Validation accuracy of GCN across hidden size and dropout (low-label
split). Performance is stable across the grid.*

### 4.6 Class imbalance (weighted loss)

The classes are mildly imbalanced (4,103 / 7,875 / 7,739 nodes). We tried an
inverse-frequency **class-weighted** cross-entropy for GCN (Setup A). It traded a
negligible amount of accuracy for a small macro-F1 gain — 0.8410 macro-F1
(0.8465 acc) vs 0.8397 (0.8472 acc) unweighted — i.e. slightly fairer treatment
of the smaller class, as expected for a mild imbalance. Weighting is available
via `--class-weights`.

## 5. Explainability

We use PyG's **`GNNExplainer`** on a trained GCN to answer, for individual
publications, *why* the model chose a given topic. For each node the explainer
returns an **edge mask** (which citations mattered) and an **attribute mask**
(which features mattered); we visualize the influential 2-hop subgraph and the
top features, and we score each explanation with **fidelity**
(fidelity⁺ ≈ 1 means the highlighted part is necessary; fidelity⁻ ≈ 0 means it is
sufficient — both are good). Figures are in `figures/`.

**Feature-level example (node 4, "Experimental").** The most important words are
`rat`, `hepat(ic)`, `liver`, `anim(al)`, `effect`, `treatment` — exactly the
vocabulary of animal/experimental diabetes studies. The model's reasoning is
medically sensible.

![Feature importance for node 4](figures/explain_node4_features.png)

*Figure 4. Top features for node 4 ("Experimental"): the highlighted words are
typical of animal/experimental studies.*

**The explanations mirror the two regimes (a nice consistency check):**

- *Label-rich (Setup A, processed split):* explanations are **feature-driven** —
  the explainer marks very few citations as important (often 0–4 edges). This
  agrees with Section 4.1: when labels are plentiful the graph adds little.
- *Label-scarce (Setup B, public split):* explanations become **graph-driven** —
  many citations are important (≈20–40 edges) and the influential neighbours are
  predominantly of the **same class** as the target. This agrees with
  Section 4.2–4.3: when labels are scarce the model leans on the (homophilous)
  graph.

![Influential subgraph for node 18737](figures/explain_node18737_subgraph.png)

*Figure 5. Influential 2-hop subgraph for a node in the low-label setting
(thicker edge = more important citation). The influential neighbours are mostly
of the same class as the target node.*

**Quality of the explanations.** We average two metrics over 15 correctly
classified nodes and compare GNNExplainer against a random-mask baseline.
*Fidelity⁺* is the fraction of nodes whose prediction changes when the
highlighted part is removed (higher = more necessary); we also report the average
number of "important" edges (mask > 0.1) as a sparsity measure.

| Dataset | Method | Fidelity⁺ | Important edges |
|---------|--------|-----------|-----------------|
| Setup A (processed) | GNNExplainer | **0.67** | **5.5** |
| Setup A (processed) | Random baseline | 0.40 | 39,907 |
| Setup B (planetoid) | GNNExplainer | **0.47** | **386** |
| Setup B (planetoid) | Random baseline | 0.13 | 79,750 |

On both datasets GNNExplainer is **more faithful** (higher fidelity⁺) and
**vastly sparser** (orders of magnitude fewer important edges) than random, so
the explanations are meaningful rather than accidental. The label-rich setting
yields much smaller explanations (≈5 edges) than the label-scarce one (≈386),
again mirroring how much the model relies on the graph.

So the explanations are not only locally plausible but also globally consistent
with the quantitative results. (Graph-specific methods: E. Tużnik; feature
importance: M. Seliga.)

## 6. Conclusions

- **The value of the graph depends on label availability.** With many labels
  (Setup A) a feature-only baseline is very strong and GNNs add little (GraphSAGE
  best, 0.87). With few labels (Setup B) every GNN beats the baseline and GCN
  leads by ~6 points (0.77 vs 0.71).
- **High homophily (0.80) explains why** message passing helps: citations mostly
  connect papers of the same topic.
- **Explanations are consistent with the metrics:** they are feature-driven in
  the label-rich regime and graph-driven in the label-scarce regime, and they are
  medically plausible at the word level.
- **Confusion analysis:** the hardest distinction is Type 1 vs Type 2 diabetes;
  the "Experimental" class is the smallest and slightly harder overall.

## 7. Limitations and future work

- **One dataset.** All experiments use PubMed-Diabetes. The conclusions about
  label availability and homophily would be stronger if confirmed on other
  citation graphs (e.g. Cora, CiteSeer) with different homophily levels.
- **Shallow, lightly tuned models.** We use compact 2-layer networks and a small
  hyperparameter grid. Deeper models, more aggregation variants, or proper tuning
  (e.g. Optuna, as in the thesis code) could shift the rankings — though the
  sensitivity analysis suggests gains would be modest.
- **Transductive only.** GraphSAGE is used transductively; its inductive
  capability (predicting on unseen nodes/graphs) is not evaluated.
- **Explanation fidelity is moderate.** GNNExplainer beats a random baseline but
  its absolute fidelity is not very high; comparing additional explainers
  (PGExplainer, attention-based) and reporting more explanation metrics would
  strengthen the interpretability analysis.
- **Results are averaged over 3 seeds**, which captures variance but a larger
  number of seeds would tighten the confidence in small differences (e.g. GAT
  vs GraphSAGE).

## References

1. Kipf, T. N., & Welling, M. (2017). *Semi-Supervised Classification with Graph
   Convolutional Networks.* ICLR.
2. Veličković, P., et al. (2018). *Graph Attention Networks.* ICLR.
3. Hamilton, W., Ying, R., & Leskovec, J. (2017). *Inductive Representation
   Learning on Large Graphs* (GraphSAGE). NeurIPS.

## Appendix — How to reproduce

```bash
# 0. One-shot: regenerate every result and figure
bash reproduce.sh

# --- or step by step ---

# 1. Prepare the data (downloads PubMed-Diabetes, writes processed tensors)
#    run the notebooks in notebooks/prepare_data/ (01 then 02)

# 2. Train a single model
poetry run python -m src.train --model gcn          # or: mlp | gat | sage

# 3. Compare all models over seeds, on each split
poetry run python -m src.experiments --dataset processed   # Setup A (70/15/15)
poetry run python -m src.experiments --dataset planetoid   # Setup B (60 train)

# 4. Figures (confusion matrix, per-class F1, t-SNE)
poetry run python -m src.figures --model sage --dataset processed

# 5. Explanations (GNNExplainer: subgraph + feature importance)
poetry run python -m src.explain --dataset processed       # feature-driven
poetry run python -m src.explain --dataset planetoid       # graph-driven
```

# Graph Neural Networks for Node Classification on the PubMed-Diabetes Citation Network

**Course:** ZMUM (Advanced Machine Learning Methods)
**Authors:** Marcin Seliga, Ewa Tużnik

> Status: living document — updated as the project progresses. Sections marked
> *(in progress)* are not yet complete.

---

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

### 4.2 Setup B — low-label regime (standard split) *(in progress)*

To test the hypothesis that the graph matters most when labels are scarce, we
will repeat the comparison using the standard public split of PubMed (only 60
training nodes), as used by Kipf & Welling (2017). We expect the GNNs to clearly
beat the baseline here.

## 5. Explainability *(in progress)*

We will apply graph-specific explainability (e.g. PyG `GNNExplainer`) to a
trained model to identify, for selected publications, the influential subgraph
(neighbouring papers and citations) and the most important features, with
accompanying visualizations. (Graph-specific methods: E. Tużnik; feature
importance: M. Seliga.)

## 6. Conclusions *(preliminary)*

- A simple feature-only model is a surprisingly strong baseline on PubMed when
  labelled data is plentiful.
- Among GNNs, GraphSAGE performed best in the label-rich setting.
- The role of the graph, and the interpretability of GNN decisions, are examined
  further in Sections 4.2 and 5.

## References

1. Kipf, T. N., & Welling, M. (2017). *Semi-Supervised Classification with Graph
   Convolutional Networks.* ICLR.
2. Veličković, P., et al. (2018). *Graph Attention Networks.* ICLR.
3. Hamilton, W., Ying, R., & Leskovec, J. (2017). *Inductive Representation
   Learning on Large Graphs* (GraphSAGE). NeurIPS.

## Appendix — How to reproduce

```bash
# 1. Prepare the data (downloads PubMed-Diabetes, writes processed tensors)
#    run the notebooks in notebooks/prepare_data/ (01 then 02)

# 2. Train a single model
poetry run python -m src.train --model gcn        # or: mlp | gat | sage

# 3. Run the full comparison (all models, several seeds)
poetry run python -m src.experiments
```

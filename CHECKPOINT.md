# Checkpoint

## Research Question

The goal of this project is to evaluate the effectiveness of Graph Neural Networks (GNNs) in node classification tasks on citation network datasets.

## Datasets

The primary dataset for this project is the Cora citation network, which consists of scientific publications classified into different categories. Each publication (node) is connected to others through citation links (edges), and each node has associated features (e.g., bag-of-words representation) derived from the text of the publication.


## Evaluation Metrics

The models will be evaluated using:

- Accuracy
- F1-score

Accuracy provides an overall measure of correctness, while F1-score accounts for potential class imbalance and offers a more robust evaluation.

## Experiments
The experiments will involve training and evaluating selected GNN architectures (e.g., GCN, GAT). The performance of these models will be compared against the baseline model that uses only node features. 
Additionally, explainability methods will be applied to ensure interpretability and transparency. Main focus will be on graph-specific explainability techniques that identify a subgraph of influential nodes and edges.


## Baseline

The baseline models for this project are node feature only based classifiers. 
Results will also be compared to the results published in the cited literature.

## References

1. Kipf, T. N., & Welling, M. (2017). Semi-supervised classification with graph convolutional networks. In ICLR.


## Responsibilities

- [ ] Setup repository: [MS]
- [ ] Data loading: [ET]
- [ ] Implement GNN architecture: [ET]
- [ ] Model tuning and training pipeline: [MS]
- [ ] Run experiments: [MS, ET]
- [ ] Explainability analysis - feature importance: [MS]
- [ ] Explainability analysis - graph-specific methods: [ET]
- [ ] Prepare final report: [MS, ET]
- [ ] Prepare presentation: [MS, ET]
- [ ] Presentation: [MS, ET]



## Milestones

1. [ ] Implement basic GNN architecture – 05.05
2. [ ] Develop model tuning and training pipeline – 19.05
3. [ ] Explainability analysis – 10.06
4. [ ] Prepare final report and presentation – 15.06
5. [ ] Presentation – 16.06


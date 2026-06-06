"""Fast smoke tests: data loads and every model runs a forward pass.

These don't train anything (so they stay quick); they just guard against the
pipeline breaking. They skip automatically if the processed data has not been
generated yet (run ``python -m src.prepare_data`` first).
"""

import pytest
import torch

from src.data import GRAPH_PYG_PATH, get_graph
from src.models import MODELS

pytestmark = pytest.mark.skipif(
    not GRAPH_PYG_PATH.exists(),
    reason="processed data missing — run `python -m src.prepare_data` first",
)


def test_graph_loads():
    g = get_graph()
    assert g.num_nodes == 19717
    assert g.num_node_features == 500
    assert int(g.y.max()) + 1 == 3
    for name in ("train_mask", "val_mask", "test_mask"):
        assert int(getattr(g, name).sum()) > 0


@pytest.mark.parametrize("name", list(MODELS))
def test_model_forward(name):
    g = get_graph()
    num_classes = int(g.y.max()) + 1
    model = MODELS[name](
        in_channels=g.num_node_features, hidden_channels=8, out_channels=num_classes
    ).eval()
    with torch.no_grad():
        out = model(g.x, g.edge_index)
    assert out.shape == (g.num_nodes, num_classes)


@pytest.mark.parametrize("name", list(MODELS))
def test_model_embeddings(name):
    g = get_graph()
    num_classes = int(g.y.max()) + 1
    model = MODELS[name](
        in_channels=g.num_node_features, hidden_channels=8, out_channels=num_classes
    ).eval()
    with torch.no_grad():
        emb = model.embeddings(g.x, g.edge_index)
    assert emb.shape[0] == g.num_nodes

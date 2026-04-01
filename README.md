# From Graphs to GraphCast: A Visual Guide to Graph Neural Networks for Science

Visual, intuition-first teaching materials for Graph Neural Networks -- from fundamentals through MeshGraphNet to GraphCast. Inspired by [Jay Alammar's](https://jalammar.github.io/) illustrated guides.

## Prerequisites

- Python (comfortable with NumPy/PyTorch)
- Basic deep learning (what a neural network is, backprop, training loops)
- No prior GNN knowledge required

## Sessions

### Session 01: GNNs to GraphCast (90 min)

| # | Material | Format | Time |
|---|----------|--------|------|
| 1 | [Graphs and GNNs](session_01_gnns_to_graphcast/01_graphs_and_gnns.md) | Markdown | 15 min |
| 2 | [PyG Fundamentals](session_01_gnns_to_graphcast/02_pyg_fundamentals.ipynb) | Colab Notebook | 20 min |
| 3 | [MeshGraphNet Explained](session_01_gnns_to_graphcast/03_meshgraphnet.md) | Markdown | 10 min |
| 4 | [MeshGraphNet Hands-On](session_01_gnns_to_graphcast/04_meshgraphnet.ipynb) | Colab Notebook | 15 min |
| 5 | [GraphCast Explained](session_01_gnns_to_graphcast/05_graphcast.md) | Markdown | 10 min |
| 6 | [GraphCast + PhysicsNeMo](session_01_gnns_to_graphcast/06_graphcast_physicsnemo.ipynb) | Colab Notebook | 15 min |
| 7 | [Session Summary](session_01_gnns_to_graphcast/session_summary.md) | Markdown | 5 min |

## Setup

**Option A: Google Colab (recommended)**

Click the notebook links above and open in Colab. Each notebook installs its own dependencies.

**Option B: Local**

```bash
pip install torch torch-geometric nvidia-physicsnemo matplotlib networkx scikit-learn
```

## Key Papers

- Kipf & Welling (2017) — [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907)
- Pfaff et al. (2021) — [Learning Mesh-Based Simulation with Graph Networks](https://arxiv.org/abs/2010.03409)
- Lam et al. (2023) — [GraphCast: Learning skillful medium-range global weather forecasting](https://arxiv.org/abs/2212.12794)

## Frameworks Used

- [PyTorch Geometric (PyG)](https://pyg.org/) — GNN library for PyTorch
- [NVIDIA PhysicsNeMo](https://github.com/NVIDIA/physicsnemo) — production physics-ML models (MeshGraphNet, GraphCast)

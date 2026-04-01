# Session Summary: From Graphs to GraphCast

## What We Covered

### 1. Graphs and GNNs
- A graph is nodes + edges; GNNs learn on this structure
- Message passing: each node aggregates information from its neighbors, then updates itself
- This is permutation equivariant — the output doesn't depend on node ordering
- PyG represents graphs with `edge_index` (COO format) and node feature matrix `x`

### 2. GCN on Cora (PyG)
- Built a 2-layer Graph Convolutional Network
- Trained on Cora citation dataset (2708 papers, 7 classes)
- Achieved ~80% test accuracy with just a few lines of code
- Saw how learned embeddings cluster by class

### 3. MeshGraphNet
- Simulation meshes ARE graphs — nodes at mesh points, edges at mesh connectivity
- Encode-Process-Decode architecture:
  - **Encode**: raw features → latent vectors (MLPs)
  - **Process**: M rounds of message passing (learned physics)
  - **Decode**: latent vectors → predicted quantities
- Trains on one-step prediction, rolls out autoregressively at inference
- NVIDIA PhysicsNeMo provides a production implementation

### 4. GraphCast
- Same Encode-Process-Decode idea, but for global weather prediction
- Multi-mesh design: lat/lon grid + icosahedral mesh
- Three edge types: grid-to-mesh, mesh-to-mesh, mesh-to-grid
- Input: 2 time steps of ERA5 reanalysis (227 variables)
- Output: 6-hour forecast, chain for 10 days
- Beats ECMWF's HRES on 90% of targets at 1000x less compute

## The Throughline

```
GCN (classify nodes)
 |
 |  Same message passing, but on meshes with physics-aware features
 v
MeshGraphNet (simulate physics)
 |
 |  Same architecture, but planetary-scale multi-mesh
 v
GraphCast (predict weather)
```

The core idea never changed: **aggregate neighbor information, update node state, repeat.**

## Further Reading

- [PyG documentation](https://pytorch-geometric.readthedocs.io/)
- [Distill.pub: A Gentle Introduction to GNNs](https://distill.pub/2021/gnn-intro/)
- [MeshGraphNet paper](https://arxiv.org/abs/2010.03409) (Pfaff et al., 2021)
- [GraphCast paper](https://arxiv.org/abs/2212.12794) (Lam et al., 2023)
- [NVIDIA PhysicsNeMo](https://github.com/NVIDIA/physicsnemo)
- [GraphCast on GitHub (DeepMind)](https://github.com/google-deepmind/graphcast)

## Next Steps

- Try MeshGraphNet on a different geometry (airfoil, deforming plate)
- Explore GenCast (diffusion-based probabilistic weather forecasting)
- Look into NeuralGCM (hybrid physics + ML atmospheric model)
- Read about attention-based GNNs (GAT) as an alternative to GCN

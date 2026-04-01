# Graphs and Graph Neural Networks

**Time: ~15 minutes | Session 1 of 3**

---

## What Is a Graph?

A graph is the simplest possible data structure: **things** and **connections between things**.

```
    A ---- B
    |      |
    |      |
    C ---- D
```

Formally:

- **Nodes** (vertices): the things (A, B, C, D)
- **Edges**: the connections (A-B, A-C, B-D, C-D)

We can represent this graph as an **adjacency matrix**:

```
        A  B  C  D
    A [ 0  1  1  0 ]
    B [ 1  0  0  1 ]
    C [ 1  0  0  1 ]
    D [ 0  1  1  0 ]
```

A 1 in position (i, j) means "node i is connected to node j." That is the entire idea.

Each node can also carry a **feature vector** — a list of numbers describing that node. Each edge can carry features too.

```
    Node A: [0.3, 1.2, -0.5]    <-- feature vector (e.g., temperature, pressure, elevation)
    Node B: [0.1, 0.8,  0.2]
    ...
```

---

## Why Graphs?

Graphs are everywhere. The moment your data has **entities with pairwise relationships**, you have a graph.

```
  SOCIAL NETWORK          MOLECULE              MESH (CFD)
  
   Alice                    O                   *---*---*
    / \                    / \                  |\ /|\ /|
  Bob  Carol              H   H                 *---*---*
    \                                           |\ /|\ /|
    Dave                                        *---*---*


  CITATION NETWORK        KNOWLEDGE GRAPH       POINT CLOUD
  
  [Paper A]               (Einstein)--[born]--> (Ulm)
     |  \                      |                  . . .
     v   v                [field]               .  .  .  .
  [Paper B] [Paper C]         |                . .  .  . .
     |                   (Physics)                . . .
     v
  [Paper D]
```

| Domain | Nodes | Edges |
|--------|-------|-------|
| Social network | People | Friendships |
| Molecule | Atoms | Bonds |
| Simulation mesh | Grid points | Mesh connectivity |
| Citation network | Papers | Citations |
| Knowledge graph | Entities | Relations |
| Point cloud | 3D points | k-nearest neighbors |

---

## The Key Insight: Structure Matters

You already believe this. CNNs exploit **grid structure** — the fact that pixels sit on a regular 2D lattice. That is why convolutions work: slide a fixed-size filter over a grid.

```
  IMAGE (regular grid)             GRAPH (irregular structure)

  +---+---+---+---+               A --- B
  | p | p | p | p |               |   / |
  +---+---+---+---+               |  /  |
  | p | p | p | p |               | /   |
  +---+---+---+---+               C --- D --- E
  | p | p | p | p |                      \
  +---+---+---+---+                       F

  CNN: fixed 3x3 filter           GNN: aggregate from neighbors
       slides over grid                 (each node has different
                                         number of neighbors)
```

A CNN is actually a special case of a GNN — one where the graph happens to be a regular 2D grid and every interior node has exactly 8 neighbors.

**GNNs generalize this to arbitrary connectivity.**

> **Key Takeaway**
>
> CNNs assume your data lives on a grid. GNNs make no such assumption.
> If your data has structure that is not a grid, you probably want a GNN.

---

## Message Passing: The Core Idea

Here is the single most important idea in this entire session.

**Each node updates itself by collecting information from its neighbors.**

That is it. That is the whole idea. Everything else is implementation detail.

Let us walk through it step by step.

### Step 0: Every node starts with some features

```
        [0.5]          [0.2]
          A ------------ B
          |              |
          |              |
          C ------------ D
        [0.8]          [0.1]
```

### Step 1: Each node "sends a message" to its neighbors

Think of it as every node shouting its current value to whoever is connected.

```
        A sends 0.5 to B, C
        B sends 0.2 to A, D
        C sends 0.8 to A, D
        D sends 0.1 to B, C
```

Visually:

```
            0.5 -->        <-- 0.2
          A ==================== B
          ||                    ||
    0.5   ||                    ||   0.2
     |    ||                    ||    |
     v    ||                    ||    v
          C ==================== D
            0.8 -->        <-- 0.1
```

### Step 2: Each node aggregates the messages it received

Using SUM as our aggregation:

```
    A receives: 0.2 (from B) + 0.8 (from C) = 1.0
    B receives: 0.5 (from A) + 0.1 (from D) = 0.6
    C receives: 0.5 (from A) + 0.1 (from D) = 0.6
    D receives: 0.2 (from B) + 0.8 (from C) = 1.0
```

### Step 3: Each node updates its own features

Combine the aggregated messages with the node's own features (e.g., pass through a neural network):

```
    A_new = NN(A_old, aggregated) = NN(0.5, 1.0)
    B_new = NN(B_old, aggregated) = NN(0.2, 0.6)
    ...
```

After one round, every node knows about its **immediate** neighbors.
After two rounds, every node knows about neighbors-of-neighbors.
After K rounds, information has propagated K hops through the graph.

```
  1 layer:   knows about 1-hop neighborhood
  2 layers:  knows about 2-hop neighborhood
  K layers:  knows about K-hop neighborhood

       K=1          K=2            K=3
        *            *              *
       /|\          /|\            /|\
      * * *        * * *          * * *
                  /| |\         /|\ /|\ 
                 * * * *       * * * * * *
                              ...and so on
```

---

## The Message Passing Equation

Now we can write it down formally. For node i at layer l+1:

```
    h_i^(l+1) = UPDATE( h_i^(l),  AGG({ h_j^(l) : j in N(i) }) )
                  |        |         |      |            |
                  |        |         |      |            +-- neighbors of i
                  |        |         |      +-- neighbor features
                  |        |         +-- aggregate (sum, mean, max, ...)
                  |        +-- node i's current features
                  +-- update function (MLP, GRU, etc.)
```

Different GNN variants just choose different AGG and UPDATE functions:

| Variant | AGG | UPDATE |
|---------|-----|--------|
| GCN (Kipf & Welling 2017) | Normalized sum | Linear + ReLU |
| GraphSAGE (Hamilton 2017) | Mean / LSTM / Pool | Concat + Linear |
| GAT (Velickovic 2018) | Attention-weighted sum | Linear |
| GIN (Xu 2019) | Sum | MLP |

But the skeleton is always the same: **aggregate neighbors, update self.**

---

## Concrete Example: One Message Passing Step

Let us trace through a full step with actual numbers. Three nodes, two edges:

```
    Node 0 ---- Node 1 ---- Node 2

    Features:
      Node 0: h_0 = [1, 0]
      Node 1: h_1 = [0, 1]
      Node 2: h_2 = [1, 1]

    Neighbors:
      N(0) = {1}
      N(1) = {0, 2}
      N(2) = {1}
```

**AGG = SUM, UPDATE = add own features to aggregated**

```
    Node 0:
      AGG = sum of neighbor features = h_1 = [0, 1]
      UPDATE = h_0 + AGG = [1, 0] + [0, 1] = [1, 1]

    Node 1:
      AGG = sum of neighbor features = h_0 + h_2 = [1, 0] + [1, 1] = [2, 1]
      UPDATE = h_1 + AGG = [0, 1] + [2, 1] = [2, 2]

    Node 2:
      AGG = sum of neighbor features = h_1 = [0, 1]
      UPDATE = h_2 + AGG = [1, 1] + [0, 1] = [1, 2]
```

After one step:

```
    Before:  [1,0] ---- [0,1] ---- [1,1]
    After:   [1,1] ---- [2,2] ---- [1,2]
```

Notice: Node 1 (the central node) now has the largest values — it aggregated from both neighbors. Its features reflect its **structural position** in the graph.

> **Key Takeaway**
>
> Message passing = aggregate neighbor info + update self.
> Stack K layers to let information flow K hops.
> Different GNN architectures are just different choices of AGG and UPDATE.

---

## Permutation Invariance and Equivariance

Here is a subtle but important property. Consider this graph:

```
    Version 1:          Version 2 (relabeled):

      A --- B              X --- Y
      |                    |
      C                    Z
```

If A=X, B=Y, C=Z (just renamed), these are the **same graph**. A GNN should produce the **same output** regardless of how we label the nodes.

More precisely:

- **Permutation invariance** (graph-level): if we predict a single value for the whole graph (e.g., "is this molecule toxic?"), relabeling nodes must not change the answer.

- **Permutation equivariance** (node-level): if we predict a value per node, relabeling nodes should just relabel the outputs in the same way.

```
    INVARIANT (graph-level prediction):
    
    f( [A, B, C], edges ) = f( [C, A, B], reordered edges ) = 0.87
         same scalar output regardless of node ordering

    EQUIVARIANT (node-level prediction):
    
    f( [A, B, C], edges ) = [y_A, y_B, y_C]
    f( [C, A, B], edges ) = [y_C, y_A, y_B]
         outputs permute with the inputs
```

Why does this matter? Because a graph has **no canonical ordering** of its nodes. Unlike an image (where pixel (0,0) is always top-left), there is no "first node." The network must be agnostic to ordering.

Message passing naturally gives us equivariance because SUM, MEAN, and MAX are all **permutation-invariant aggregations** — summing your neighbors gives the same result regardless of the order you sum them in.

> **Key Takeaway**
>
> Graphs have no inherent node ordering. GNNs must be invariant (or equivariant)
> to permutations. Message passing achieves this by using symmetric aggregation
> functions (sum, mean, max).

---

## PyG: How PyTorch Geometric Represents Graphs

In practice, you will use [PyTorch Geometric (PyG)](https://pyg.org/). Here is how it stores a graph.

Consider this graph:

```
    0 --- 1
    |   / |
    |  /  |
    | /   |
    2 --- 3
```

PyG represents it with two key tensors:

### `x` — Node feature matrix

```python
# Shape: [num_nodes, num_features]
x = torch.tensor([
    [1.0, 0.0],   # Node 0
    [0.0, 1.0],   # Node 1
    [1.0, 1.0],   # Node 2
    [0.5, 0.5],   # Node 3
])
```

### `edge_index` — Edge connectivity (COO format)

```python
# Shape: [2, num_edges]   (each column is one directed edge)
edge_index = torch.tensor([
    [0, 1, 0, 2, 1, 2, 1, 3, 2, 3],   # source nodes
    [1, 0, 2, 0, 2, 1, 3, 1, 3, 2],   # target nodes
])
```

Note: edges are stored **both directions** (0->1 and 1->0) for undirected graphs.

Visually:

```
    edge_index columns:

    col:  0    1    2    3    4    5    6    7    8    9
    src: [0]  [1]  [0]  [2]  [1]  [2]  [1]  [3]  [2]  [3]
          |    |    |    |    |    |    |    |    |    |
          v    v    v    v    v    v    v    v    v    v
    dst: [1]  [0]  [2]  [0]  [2]  [1]  [3]  [1]  [3]  [2]
```

### Putting it together

```python
from torch_geometric.data import Data

data = Data(x=x, edge_index=edge_index)

print(data)
# Data(x=[4, 2], edge_index=[2, 10])

print(data.num_nodes)    # 4
print(data.num_edges)    # 10 (5 undirected edges x 2 directions)
```

Optional attributes you will see:

| Attribute | Shape | Meaning |
|-----------|-------|---------|
| `x` | [N, F] | Node features |
| `edge_index` | [2, E] | Edge connectivity |
| `edge_attr` | [E, D] | Edge features |
| `y` | [N] or [1] | Labels (node or graph level) |
| `pos` | [N, 2] or [N, 3] | Node positions |
| `batch` | [N] | Which graph each node belongs to (for batching) |

> **Key Takeaway**
>
> PyG stores graphs as sparse edge lists (`edge_index`), not dense adjacency matrices.
> This is memory-efficient for real-world graphs, which are almost always sparse.
> The `Data` object bundles node features, edge connectivity, and labels into one object.

---

## Summary

```
    +----------------------------------------------------------+
    |                                                          |
    |   1. Graphs = nodes + edges (things + connections)       |
    |                                                          |
    |   2. GNNs generalize CNNs from grids to arbitrary       |
    |      graph structures                                    |
    |                                                          |
    |   3. Core mechanism: MESSAGE PASSING                     |
    |      - Aggregate neighbor information                    |
    |      - Update own features                               |
    |      - Stack K layers = K hops of information flow       |
    |                                                          |
    |   4. GNNs are permutation equivariant by construction    |
    |                                                          |
    |   5. PyG: edge_index + x = everything you need           |
    |                                                          |
    +----------------------------------------------------------+
```

**Next up:** We will see how MeshGraphNets use this same message passing framework to simulate physics on meshes.

# GraphCast: Global Weather Forecasting with GNNs

**Time: ~10 minutes | Session 3 of 3**

---

## The Problem

Numerical weather prediction (NWP) is one of humanity's greatest computational achievements — and one of its most expensive.

```
    Traditional NWP (e.g., ECMWF's IFS):

    +----------------+     +--------------------+     +-------------+
    | Observations   | --> | Data Assimilation  | --> | Forecast    |
    | (satellites,   |     | (4D-Var, EnKF)     |     | Model       |
    | radiosondes,   |     |                    |     | (IFS)       |
    | buoys, ...)    |     | Solve optimization |     | Solve PDEs  |
    +----------------+     | on ~10^9 grid pts  |     | on sphere   |
                           +--------------------+     +-------------+
                                                            |
                                                       ~ 1 hour on
                                                       thousands of
                                                       CPU cores
                                                            |
                                                            v
                                                      [10-day forecast]
```

ECMWF runs their Integrated Forecasting System (IFS) on a supercomputer with thousands of nodes. Each 10-day forecast takes about an hour. They run it four times daily.

GraphCast produces a **10-day forecast in under 60 seconds on a single TPU.**

---

## GraphCast's Key Insight: Weather on a Sphere as a Multi-Mesh Graph

The Earth's atmosphere lives on a sphere, not a flat grid. GraphCast's central design decision is to represent the sphere using a **multi-mesh graph** with three distinct edge types.

```
    THE THREE COMPONENTS OF GRAPHCAST'S GRAPH

    1. GRID NODES (lat/lon)          2. MESH NODES (icosahedron)
    
       . . . . . . . . .               *-------*
       . . . . . . . . .              / \     / \
       . . . . . . . . .             /   \   /   \
       . . . . . . . . .            *-----*-*-----*
       . . . . . . . . .             \   / \ \   /
       . . . . . . . . .              \ /   \ \ /
       . . . . . . . . .               *-----*-*
                                        \   / \ 
       ~1 million points                 \ /   \
       (0.25 deg resolution)              *-----*
                                      
                                       ~40K nodes
                                       (6 refinement levels)
```

### The Icosahedral Mesh

Start with an icosahedron (20 faces) and refine it 6 times:

```
    Level 0: Icosahedron          Level 1: Refine          Level 2+: Keep going
    (12 nodes, 20 faces)          (42 nodes, 80 faces)     (...)
    
         *                             *                         *
        / \                           /|\                       /|\ 
       /   \                         / | \                     / | \
      /     \                       *--*--*                   *--*--*
     /       \                     / \ | / \                 /|\ | /|\
    *---------*                   /   \|/   \               * | *-* | *
     \       /                   *-----*-----*             /|\|/|\|/|\|/
      \     /                     \   /|\   /             * * * * * * *
       \   /                       \ / | \ /               ...
        \ /                         *--*--*
         *                            \|/
                                       *

    12 nodes                      42 nodes                ~40,000 nodes
```

This gives a roughly uniform sampling of the sphere — no pole singularity, no wasted resolution.

### Three Edge Types

```
    GRID-to-MESH              MESH-to-MESH              MESH-to-GRID
    
    . . . . . . .             *-------*                  *-------*
    . .\.  |. . .            / \     / \                 |\.  ./|
    . . *--+ . . .          /   \   /   \                | .\/. |
    . ./. .|. . .          *-----*-*-----*               | ./\. |
    . . . . . . .           \   / \ \   /                |/. .\.|
                             \ /   \ \ /                 . . . . .
    Each grid point           *-----*-*                  . . . . .
    sends to nearby          Message passing             Each mesh node
    mesh nodes               within the mesh             sends back to
                             (long-range!)               nearby grid pts
```

Why this design?

- **Grid-to-mesh**: injects the atmospheric state into the mesh
- **Mesh-to-mesh**: efficient long-range communication (a few hops on the mesh spans thousands of km on the grid)
- **Mesh-to-grid**: reads out predictions back to the lat/lon grid

> **Key Takeaway**
>
> The multi-mesh is GraphCast's secret weapon. The icosahedral mesh acts as a
> "highway network" for long-range spatial communication. Instead of needing
> hundreds of message passing steps on the fine grid, information travels
> efficiently through the coarse mesh in just ~16 steps.

---

## Architecture: Encode-Process-Decode (Again)

GraphCast uses the exact same Encode-Process-Decode skeleton as MeshGraphNet. If you understood the previous section, you already understand this.

```
    +===========================================================================+
    |                         GraphCast Architecture                            |
    +===========================================================================+
    |                                                                           |
    |   INPUT: 2 time steps of ERA5 data (t-6h, t), 227 variables              |
    |          at 0.25 deg resolution (721 x 1440 = ~1M grid points)            |
    |                                                                           |
    |   +-----------+     +-------------------+     +-----------+               |
    |   |           |     |                   |     |           |               |
    |   |  ENCODER  |     |     PROCESSOR     |     |  DECODER  |               |
    |   |           |     |                   |     |           |               |
    |   | Grid node |     | 16 rounds of GNN  |     | Mesh node |               |
    |   | features  |     | message passing   |     | latents   |               |
    |   | --> MLP   |     | on the icosahedral|     | --> MLP   |               |
    |   |           |     | mesh              |     | --> grid  |               |
    |   | Grid-to-  |     |                   |     |    preds  |               |
    |   | mesh edges|     | Mesh-to-mesh edges|     |           |               |
    |   | --> MLP   |     | --> MLP updates   |     | Mesh-to-  |               |
    |   |           |     |                   |     | grid edges|               |
    |   +-----------+     +-------------------+     +-----------+               |
    |        |                     |                      |                     |
    |   Grid --> Mesh         Mesh <--> Mesh          Mesh --> Grid             |
    |                                                                           |
    |   OUTPUT: 6-hour forecast of all 227 variables                            |
    |                                                                           |
    +===========================================================================+
```

### The Three Phases in Detail

```
    Phase 1: ENCODE (Grid --> Mesh)

    Grid point (lat=40, lon=-74):
      [T_2m(t), T_2m(t-6h), u_10m(t), u_10m(t-6h), ..., cos(lat), sin(lon), ...]
       \______ 227 vars x 2 timesteps + static features ______/
                                    |
                                   MLP
                                    |
                                    v
                          128-dim latent vector

    Then: send grid latents to nearby mesh nodes via grid-to-mesh edges


    Phase 2: PROCESS (Mesh <--> Mesh, 16 rounds)

    Round 1:  [mesh latents] --GNN--> [updated mesh latents]
    Round 2:  [mesh latents] --GNN--> [updated mesh latents]
    ...
    Round 16: [mesh latents] --GNN--> [updated mesh latents]

    Each round: same message passing as MeshGraphNet
      - Update edges with MLP([e_ij, h_i, h_j])
      - Aggregate to nodes
      - Update nodes with MLP([h_i, agg])
      - Residual connection


    Phase 3: DECODE (Mesh --> Grid)

    Mesh node latents --> mesh-to-grid edges --> grid node latents
                                                       |
                                                      MLP
                                                       |
                                                       v
                                              Predicted residuals
                                              (change from t to t+6h)
```

Like MeshGraphNet, GraphCast predicts **residuals** (the change), not the absolute state.

```
    forecast(t+6h) = state(t) + predicted_residual
```

---

## Input, Output, and Autoregressive Rollout

### Input

Two consecutive ERA5 snapshots, 6 hours apart:

```
    t - 6h                    t (current)
    
    +-------------------+     +-------------------+
    | 227 variables     |     | 227 variables     |
    | at each of ~1M    |     | at each of ~1M    |
    | grid points       |     | grid points       |
    |                   |     |                   |
    | Surface:          |     | Surface:          |
    |   T_2m, u_10m,    |     |   T_2m, u_10m,    |
    |   v_10m, MSLP,    |     |   v_10m, MSLP,    |
    |   ...             |     |   ...             |
    |                   |     |                   |
    | Pressure levels:  |     | Pressure levels:  |
    |   T, u, v, Z, q   |     |   T, u, v, Z, q   |
    |   at 37 levels    |     |   at 37 levels    |
    +-------------------+     +-------------------+
            |                         |
            +---- concatenated -------+
                       |
                       v
                 Model input
```

Two time steps let the model infer **tendencies** (is the temperature rising or falling?) without explicit velocity inputs.

### Autoregressive Rollout

Each forward pass predicts 6 hours ahead. Chain them for longer forecasts:

```
    t=0     t=6h    t=12h   t=18h   t=24h          t=240h (10 days)
     |       |       |       |       |                |
     v       v       v       v       v                v
    [s_0] -> [s_1] -> [s_2] -> [s_3] -> [s_4] -> ... -> [s_40]
         GC      GC      GC      GC      GC           GC

    40 forward passes = 10-day forecast
    Total time: < 60 seconds on one TPU
```

Training uses **autoregressive loss over multiple steps** (up to 12 steps / 72 hours) to keep rollouts stable.

---

## Results

GraphCast (Lam et al., 2023) beats ECMWF's HRES (their best deterministic model) on **90% of 2,760 evaluation targets** (variable x pressure level x lead time).

```
    Skill comparison (lower RMSE = better):

    Lead time    HRES        GraphCast     Winner
    -----------------------------------------------
    1 day        ####        ###           GraphCast
    3 days       ########    ######        GraphCast  
    5 days       ############  ##########  GraphCast
    7 days       ################  ##############  Close
    10 days      ####################  ##################  Close

    GraphCast advantages:
    - Wins at nearly all lead times for most variables
    - Especially strong for upper-air variables (Z500, T850)
    - Runs 1000x faster than HRES
    
    GraphCast limitations:
    - Slightly less sharp (smoother) at long lead times
    - Trained on reanalysis (ERA5), not real-time observations
    - No built-in uncertainty quantification (see GenCast for that)
```

Since publication, ECMWF has started running their own ML models (AIFS) operationally alongside traditional NWP.

---

## GraphCast in PhysicsNeMo

NVIDIA provides a production-grade implementation of GraphCast in PhysicsNeMo:

```
    PhysicsNeMo GraphCast Stack:

    +------------------------------------------------------+
    |  PhysicsNeMo                                         |
    |                                                      |
    |  +------------------+                                |
    |  | GraphCast Model  |  Pre-trained checkpoints       |
    |  |                  |  (0.25 deg, ERA5-trained)      |
    |  +------------------+                                |
    |           |                                          |
    |  +------------------+                                |
    |  | Graph Builder    |  Constructs the multi-mesh     |
    |  |                  |  icosahedral graph              |
    |  +------------------+                                |
    |           |                                          |
    |  +------------------+                                |
    |  | Data Pipeline    |  ERA5 ingestion, normalization |
    |  |                  |  Handles 0.25 deg regridding   |
    |  +------------------+                                |
    |           |                                          |
    |  +------------------+                                |
    |  | Multi-GPU Train  |  Distributed training on       |
    |  | / Inference      |  DGX clusters                  |
    |  +------------------+                                |
    |                                                      |
    +------------------------------------------------------+
```

If you want to fine-tune GraphCast on regional data, run inference at scale, or extend the architecture, PhysicsNeMo is the starting point.

---

## The Full Arc: From GNNs to GraphCast

Let us zoom out and see the thread that connects everything in this session:

```
    LEVEL 1: Message Passing (01_graphs_and_gnns)
    
      h_i' = UPDATE(h_i, AGG({h_j : j in N(i)}))
      
      The universal building block.
      
             |
             | apply to simulation meshes
             v
             
    LEVEL 2: MeshGraphNet (03_meshgraphnet)
    
      Encode --> Process (M rounds GNN) --> Decode
      
      Learns physics on a single mesh.
      100x-1000x faster than traditional solvers.
      
             |
             | scale to the entire planet
             v
             
    LEVEL 3: GraphCast (05_graphcast)
    
      Same Encode-Process-Decode, but with:
      - Multi-mesh graph (grid + icosahedron)
      - Three edge types for efficient global communication
      - 227 atmospheric variables, ~1M grid points
      
      Beats operational weather forecasting.
      Runs in < 60 seconds instead of ~1 hour.
```

The progression is clean: same core idea (message passing), same architecture (encode-process-decode), applied at increasing scale.

> **Key Takeaway**
>
> GraphCast = MeshGraphNet + multi-mesh graph + planetary scale.
> The same message passing mechanism that simulates flow around a cylinder
> can forecast weather for the entire Earth. The architectural innovation is
> the icosahedral multi-mesh that enables efficient long-range communication
> on the sphere.

---

## Summary

```
    +----------------------------------------------------------+
    |                                                          |
    |   1. Weather prediction is a graph problem:              |
    |      atmosphere on a sphere --> multi-mesh graph          |
    |                                                          |
    |   2. Multi-mesh = grid nodes + icosahedral mesh nodes    |
    |      + three edge types (grid->mesh, mesh->mesh,         |
    |        mesh->grid)                                       |
    |                                                          |
    |   3. Same encode-process-decode as MeshGraphNet          |
    |      - Encoder: atmospheric state to latent              |
    |      - Processor: 16 rounds GNN on icosahedral mesh     |
    |      - Decoder: latent to 6h forecast residual           |
    |                                                          |
    |   4. Input: 2 ERA5 snapshots (t-6h, t), 227 vars        |
    |      Output: 6h forecast, rolled out to 10 days          |
    |                                                          |
    |   5. Beats HRES on 90% of targets, runs 1000x faster    |
    |                                                          |
    |   6. PhysicsNeMo provides production implementation      |
    |                                                          |
    +----------------------------------------------------------+
```

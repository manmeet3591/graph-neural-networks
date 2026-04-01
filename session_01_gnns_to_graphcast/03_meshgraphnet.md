# MeshGraphNets: Learning Physics on Meshes

**Time: ~10 minutes | Session 2 of 3**

---

## The Problem

Simulating physics is expensive. A single computational fluid dynamics (CFD) run — say, airflow over a wing — can take **hours to days** on a supercomputer. Engineers need hundreds of these runs to explore design variations.

```
    Traditional CFD Pipeline:

    [CAD Geometry] --> [Mesh Generation] --> [Navier-Stokes Solver] --> [Result]
                                                    |
                                              Hours to days
                                             on HPC clusters
```

What if a neural network could learn to approximate the solver? One forward pass in milliseconds instead of hours of iteration.

That is what MeshGraphNets do.

---

## Key Idea: A Mesh IS a Graph

The critical observation is embarrassingly simple. Look at any simulation mesh:

```
    CFD MESH (e.g., flow around a cylinder)

         *---*---*---*---*---*
        /|  /|  /|  /|  /|  /|
       * | * | * | * | * | * |
       | *-|-*-|-*-|-*-|-*-|-*
       |/  |/  |/  |/  |/  |/
       *---*---*---*---*---*
      /|  /|  /|     /|  /|
     * | * | * |    * | * |
     | *-|-*-|-*    | *-|-*
     |/  |/  |/     |/  |/
     *---*---*      *---*
            \       /
             \     /
              *---*           <-- refined near cylinder
             /     \
            *-------*
```

A mesh is literally nodes (grid points) connected by edges (mesh connectivity). **It is already a graph.**

```
    MESH                              GRAPH

    *---*---*                    Node 0 --- Node 1 --- Node 2
    |  /|  /|                      |  \       |     /  |
    | / | / |         ====>        |   \      |    /   |
    |/  |/  |                      |    \     |   /    |
    *---*---*                    Node 3 --- Node 4 --- Node 5

    Points with (x,y)            Nodes with features:
    coordinates                  [velocity_x, velocity_y,
                                  pressure, node_type, ...]
```

Each mesh node becomes a graph node carrying physics quantities (velocity, pressure, temperature). Each mesh edge becomes a graph edge carrying geometric info (relative position, distance).

> **Key Takeaway**
>
> Simulation meshes are already graphs. MeshGraphNets simply run message passing
> on the mesh connectivity to learn the physics update rules, replacing the
> traditional PDE solver.

---

## The Encode-Process-Decode Architecture

MeshGraphNets follow a clean three-stage pipeline. This same architecture appears again in GraphCast, so learn it well.

```
    +-------------+      +------------------+      +-------------+
    |             |      |                  |      |             |
    |   ENCODER   | ---> |    PROCESSOR     | ---> |   DECODER   |
    |             |      |                  |      |             |
    | node feats  |      |  M rounds of     |      | latent -->  |
    | edge feats  |      |  message passing |      | predicted   |
    |     |       |      |  on the graph    |      | next-step   |
    |     v       |      |                  |      | quantities  |
    |   MLP       |      |  GNN GNN GNN ... |      |   MLP       |
    |   MLP       |      |  (M = 15 typ.)   |      |             |
    |             |      |                  |      |             |
    +-------------+      +------------------+      +-------------+
         |                       |                       |
    Raw features            Latent space            Predictions
    (physical units)        (learned repr.)         (physical units)
```

### Stage 1: Encoder

Map raw physical quantities into a learned latent space.

```
    Node features:                          Latent node embeddings:
    [vel_x, vel_y, pressure,    -- MLP -->  [z_0, z_1, ..., z_127]
     node_type, ...]                        (128-dim learned vector)

    Edge features:                          Latent edge embeddings:
    [delta_x, delta_y,          -- MLP -->  [z_0, z_1, ..., z_127]
     distance, ...]                         (128-dim learned vector)
```

Why encode? Because raw physical quantities live in different scales and units. The encoder normalizes everything into a common latent space where the processor can work effectively.

### Stage 2: Processor

This is where the magic happens. Run **M rounds** of message passing on the graph (typically M = 15).

```
    Round 1          Round 2                  Round M
    
    h_i^(0)  --->  h_i^(1)  --->  ...  --->  h_i^(M)
    
    Each round:
    
      1. Update edge latents:
         e_ij' = MLP( [e_ij, h_i, h_j] )
         
      2. Aggregate edge messages to nodes:
         m_i = SUM( e_ij' for all j in N(i) )
         
      3. Update node latents:
         h_i' = MLP( [h_i, m_i] )
         
      4. Residual connection:
         h_i^(new) = h_i + h_i'
```

Visually for one round:

```
                    e_01
    [h_0] =================== [h_1]
      |   \                 /   |
      |    \    e_02       /    |
      |     \             /     |
      |      \           /      |
      |       \         /       |
      |        [h_2]            |
      |        /    \           |
      |  e_23 /      \ e_24    |
      |      /        \        |
      |    [h_3]    [h_4]      |
      |                        |
      +--------  e_04  --------+

    For node 2:
      1. Compute messages on edges e_02, e_23, e_24
      2. Sum incoming messages: m_2 = e_02' + e_23' + e_24'
      3. Update: h_2' = MLP([h_2, m_2])
      4. Residual: h_2_new = h_2 + h_2'
```

15 rounds means information propagates 15 hops through the mesh. For a well-constructed mesh, this is enough to capture long-range interactions.

### Stage 3: Decoder

Map latent node embeddings back to physical predictions.

```
    Latent node embedding:           Predicted acceleration:
    [z_0, z_1, ..., z_127]  -- MLP -->  [a_x, a_y]
```

The decoder predicts **accelerations** (change in velocity), not positions directly. The next velocity is then:

```
    v^(t+1) = v^(t) + dt * a_predicted
    x^(t+1) = x^(t) + dt * v^(t+1)
```

Predicting residuals (accelerations) rather than absolute values helps the network focus on what is changing.

> **Key Takeaway**
>
> Encode-Process-Decode is the standard GNN architecture for physics:
> - Encoder: raw features --> latent (MLPs)
> - Processor: M rounds of message passing (the GNN)
> - Decoder: latent --> predictions (MLP)
> This same pattern appears in GraphCast, GenCast, and many other models.

---

## Training and Rollout

### Training: One-Step Supervised Learning

```
    Training pair:

    State at time t          State at time t+1
    (from simulator)         (from simulator)

    [positions, velocities,       [positions, velocities,
     pressures, ...]               pressures, ...]
           |                              |
           v                              v
    +------------------+           Ground truth
    | MeshGraphNet     | ------>   next state
    | (one forward     |              |
    |  pass)           |              v
    +------------------+         Loss = MSE(predicted, ground truth)
           |
           v
    Predicted next state
```

The loss is straightforward: mean squared error between predicted and actual next-step quantities.

Training data comes from a traditional simulator. You run the expensive solver once to generate trajectories, then train the network to replicate those trajectories cheaply.

### Rollout: Autoregressive Chaining

At inference time, chain one-step predictions to simulate long trajectories:

```
    t=0        t=1        t=2        t=3        t=4
     |          |          |          |          |
     v          v          v          v          v
    [s_0] --> [s_1] --> [s_2] --> [s_3] --> [s_4] --> ...
          MGN      MGN      MGN      MGN
        (predict (predict (predict (predict
         1 step)  1 step)  1 step)  1 step)
```

Each step feeds the model's own prediction as the next input. Errors accumulate, so training with **noise injection** (adding small noise to inputs during training) is critical for stable rollouts.

---

## Applications

MeshGraphNets have been demonstrated on a range of physics problems:

```
    CYLINDER FLOW              AIRFOIL                DEFORMING PLATE
    
    ---------->                  /\                    +---------+
    ---------->                 /  \                   |         |
    ----> O ---->              /    \                  |    F    |
    ---------->               /______\                 |    |    |
    ---------->                                       +----v----+
    
    Predict velocity &        Predict pressure        Predict stress &
    pressure fields           distribution            displacement
    around cylinder           over airfoil            under load
```

In all cases, the trained model runs **orders of magnitude faster** than the traditional solver, enabling real-time simulation, design optimization, and interactive exploration.

---

## Connection to PhysicsNeMo (NVIDIA Modulus)

NVIDIA packages MeshGraphNets in their [PhysicsNeMo](https://github.com/NVIDIA/PhysicsNeMo) framework (formerly Modulus) for production use.

```
    What PhysicsNeMo provides:

    +-----------------------------------------------------+
    |  PhysicsNeMo                                        |
    |                                                     |
    |  +---------------+  +------------+  +------------+  |
    |  | MeshGraphNet  |  | GraphCast  |  | FourCastNet|  |
    |  | (this lecture)|  | (next!)    |  | (FFT-based)|  |
    |  +---------------+  +------------+  +------------+  |
    |                                                     |
    |  + Multi-GPU training     + Optimized data loaders  |
    |  + ONNX export            + Checkpoint management   |
    |  + Example configs        + Distributed inference   |
    +-----------------------------------------------------+
```

If you are going to deploy a mesh-based GNN at scale, PhysicsNeMo is the production path. It handles the engineering so you can focus on the science.

> **Key Takeaway**
>
> MeshGraphNets replace expensive PDE solvers with learned message passing on
> the simulation mesh. Train once on simulator data, then predict in milliseconds.
> The Encode-Process-Decode architecture is the standard blueprint.

---

## Summary

```
    +----------------------------------------------------------+
    |                                                          |
    |   1. Simulation meshes are naturally graphs              |
    |                                                          |
    |   2. MeshGraphNets run message passing on the mesh       |
    |      to learn the physics update rule                    |
    |                                                          |
    |   3. Architecture: Encode --> Process --> Decode          |
    |      - Encoder: features to latent (MLP)                 |
    |      - Processor: M rounds message passing (GNN)         |
    |      - Decoder: latent to predictions (MLP)              |
    |                                                          |
    |   4. Train on one-step prediction, roll out              |
    |      autoregressively at inference                       |
    |                                                          |
    |   5. Orders of magnitude faster than traditional         |
    |      solvers once trained                                |
    |                                                          |
    +----------------------------------------------------------+
```

**Next up:** GraphCast takes this exact architecture and scales it to the entire planet for weather prediction.

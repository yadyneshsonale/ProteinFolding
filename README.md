# AI-HPC Hybrid Graph Diffusion Simulation

This project implements a **high-performance hybrid AI + HPC simulation** for large-scale **graph diffusion dynamics** using **OpenMP parallelism** and a **neural network surrogate model**.

The system simulates diffusion across large graphs while accelerating computation using a learned surrogate model trained from simulation checkpoints.

---

# Overview

The program simulates **diffusion dynamics on large graphs** using:

- **Sparse graph representation (CSR format)**
- **Parallel computation with OpenMP**
- **Replica-based simulations**
- **Checkpointing system**
- **Neural network surrogate acceleration**

The simulation begins using a traditional **HPC diffusion kernel**, and once enough checkpoints are collected, a **neural network surrogate model** is trained to approximate diffusion behavior and accelerate computation.

---

# Key Features

### 1. High Performance Parallelism
- OpenMP-based parallelization
- Parallel replicas of graph simulations
- Parallel sparse matrix-vector operations (SpMV)

### 2. Sparse Graph Representation
Graphs are stored using **Compressed Sparse Row (CSR)** format:
- Efficient memory usage
- Fast neighbor traversal

### 3. Diffusion Simulation
The simulation computes diffusion using a **stabilized Laplacian diffusion step**:

```

u_new = (u + diffusion from neighbors) / (1 + diffusion_coeff * degree)

```

This implicit-like scheme improves numerical stability.

### 4. Neural Network Surrogate Model

A **2-layer neural network** learns the diffusion dynamics.

Architecture:

```

Input Layer  → Hidden Layer (ReLU) → Output Layer
N nodes          64 neurons          N nodes

```

Initialization uses **Xavier initialization**.

### 5. Hybrid AI + HPC Computation

After enough checkpoints:

1. HPC diffusion step runs
2. Neural network predicts next state
3. Results are blended:

```

hybrid_state =
hybrid_weight * HPC_result

* (1 - hybrid_weight) * NN_prediction

```

### 6. Checkpointing System

Every fixed interval:

- Current diffusion state is stored
- L2 error is recorded
- Checkpoints are used to train the surrogate model

---

# Architecture

```

```
            +------------------+
            | Graph Generator  |
            +------------------+
                     |
                     v
            +------------------+
            | Diffusion Kernel |
            |  (OpenMP SpMV)   |
            +------------------+
                     |
                     v
            +------------------+
            | Checkpoint Store |
            +------------------+
                     |
                     v
            +------------------+
            | Surrogate Model  |
            |  (Neural Net)    |
            +------------------+
                     |
                     v
            +------------------+
            | Hybrid Blending  |
            +------------------+
                     |
                     v
            Next Simulation Step
```

```

---

# Data Structures

### GraphCSR

Stores graph in compressed sparse row format.

```

typedef struct {
int *row_ptr;
int *col_idx;
double *values;
int num_nodes;
int num_edges;
double *degree;
} GraphCSR;

```

---

### SurrogateModel

Two-layer neural network.

```

typedef struct {
NNLayer *layers;
int num_layers;
double learning_rate;
} SurrogateModel;

```

---

### ReplicaState

Each parallel replica maintains:

- Graph
- Diffusion state
- Predicted state
- Hybrid state
- Checkpoints
- Surrogate model

---

# Simulation Workflow

1. Generate random graph (Erdos-Renyi)
2. Initialize diffusion state
3. Run diffusion steps
4. Save checkpoints periodically
5. Train surrogate model
6. Enable hybrid AI + HPC acceleration
7. Continue simulation

---

# Parallel Execution

Parallelism occurs at two levels:

### 1. Replica-Level Parallelism

```

#pragma omp parallel for
simulate_replica(...)

```

Each replica runs an independent simulation.

### 2. Kernel-Level Parallelism

Inside diffusion computation:

```

#pragma omp parallel for

````

Used for:

- diffusion computation
- neural network forward pass
- error computation
- state updates

---

# Requirements

- GCC / Clang
- OpenMP support
- Linux / macOS environment

---

# Compilation

Compile using GCC with OpenMP:

```bash
gcc -O3 -fopenmp openmp.c -o diffusion_sim
````

---

# Running the Program

```
./diffusion_sim [replicas] [nodes] [steps] [diffusion_coeff]
```

Example:

```
./diffusion_sim 8 100 1000 0.01
```

Parameters:

| Parameter       | Description                            |
| --------------- | -------------------------------------- |
| replicas        | Number of parallel simulation replicas |
| nodes           | Number of nodes in graph               |
| steps           | Number of diffusion steps              |
| diffusion_coeff | Diffusion coefficient                  |

---

# Example Output

```
AI-HPC Hybrid: Graph Diffusion with Checkpointing

Replicas: 8 | Nodes: 100 | Steps: 1000

Replica 0: Nodes=100, Energy=0.981234, Checkpoints=20, Surrogate=1
Replica 1: Nodes=100, Energy=0.975432, Checkpoints=20, Surrogate=1

Total Execution Time: 2.31 seconds
```

---

# Performance Characteristics

Time complexity:

```
Diffusion Step ≈ O(E)
Neural Network ≈ O(N * hidden_size)
```

Where:

* **N** = nodes
* **E** = edges

The surrogate model can significantly reduce computation cost for long simulations.

---

# Possible Extensions

* GPU acceleration with CUDA
* Distributed simulation with MPI
* Graph datasets from real networks
* Deeper neural surrogate models
* Adaptive hybrid weights
* Graph neural networks (GNN)

---

# Applications

This framework can be used for:

* Large-scale diffusion simulations
* Epidemic modeling
* Information propagation in networks
* Physical diffusion processes
* Hybrid AI-HPC research

---

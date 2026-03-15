#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
#include <string.h>

/* ============================================================================
 * AI-HPC HYBRID ACCELERATION: LARGE-SCALE GRAPH DIFFUSION DYNAMICS
 * 
 * Fixed version with proper memory management
 * ============================================================================ */

#define MAX_NODES 10000
#define MAX_EDGES 100000
#define NUM_DIFFUSION_STEPS 1000
#define CHECKPOINT_INTERVAL 50
#define LEARNING_RATE 0.01
#define NUM_REPLICAS 8
#define HIDDEN_LAYER_SIZE 64
#define NUM_EPOCHS 10

#define SUCCESS 0
#define CHECKPOINT_ERROR -3

/* ============================================================================
 * DATA STRUCTURES
 * ============================================================================ */

typedef struct {
    int *row_ptr;
    int *col_idx;
    double *values;
    int num_nodes;
    int num_edges;
    double *degree;
} GraphCSR;

typedef struct {
    int step;
    double *node_values;
    double total_error;
} DiffusionCheckpoint;

typedef struct {
    double *weights;
    double *biases;
    int input_size;
    int output_size;
} NNLayer;

typedef struct {
    NNLayer *layers;
    int num_layers;
    double learning_rate;
} SurrogateModel;

typedef struct {
    DiffusionCheckpoint *checkpoints;
    int num_checkpoints;
    int capacity;
} CheckpointBuffer;

typedef struct {
    int replica_id;
    GraphCSR *graph;
    double *diffusion_state;
    double *predicted_state;
    double *hybrid_state;
    CheckpointBuffer checkpoints;
    SurrogateModel *surrogate;
    int use_surrogate;
    double hybrid_weight;
} ReplicaState;

/* ============================================================================
 * GRAPH INITIALIZATION (CSR Format)
 * ============================================================================ */

GraphCSR* create_erdos_renyi_graph(int num_nodes, double edge_probability) {
    GraphCSR *graph = (GraphCSR *)malloc(sizeof(GraphCSR));
    if (!graph) return NULL;
    
    graph->num_nodes = num_nodes;
    graph->row_ptr = (int *)calloc(num_nodes + 1, sizeof(int));
    graph->col_idx = (int *)malloc(MAX_EDGES * sizeof(int));
    graph->values = (double *)malloc(MAX_EDGES * sizeof(double));
    graph->degree = (double *)calloc(num_nodes, sizeof(double));
    
    if (!graph->row_ptr || !graph->col_idx || !graph->values) {
        return NULL;
    }
    
    int edge_count = 0;
    for (int i = 0; i < num_nodes; i++) {
        graph->row_ptr[i] = edge_count;
        for (int j = 0; j < num_nodes; j++) {
            if (i != j && (double)rand() / RAND_MAX < edge_probability) {
                if (edge_count < MAX_EDGES) {
                    graph->col_idx[edge_count] = j;
                    graph->values[edge_count] = 1.0 / sqrt((double)(i + j + 2));
                    graph->degree[i]++;
                    edge_count++;
                }
            }
        }
    }
    graph->row_ptr[num_nodes] = edge_count;
    graph->num_edges = edge_count;
    
    return graph;
}

void free_graph(GraphCSR *graph) {
    if (graph) {
        free(graph->row_ptr);
        free(graph->col_idx);
        free(graph->values);
        free(graph->degree);
        free(graph);
    }
}

/* ============================================================================
 * HPC CORE - Sparse Diffusion Kernel (CSR SpMV)
 * ============================================================================ */

void compute_laplacian_diffusion_step(const GraphCSR *graph,
                                       const double *current_state,
                                       double *next_state,
                                       double diffusion_coeff,
                                       int num_nodes) {
    /* FIXED: Use implicit-like scheme for stability
     * Instead of: u_new = (I + dt*L) * u  (unstable for large dt)
     * Use:        u_new = u / (1 + dt*D) with neighbor diffusion
     * 
     * This damps oscillations and prevents explosion
     */
    
    #pragma omp parallel for schedule(guided)
    for (int i = 0; i < num_nodes; i++) {
        /* Denominator: prevents growth (more stable than adding) */
        double denominator = 1.0 + diffusion_coeff * graph->degree[i];
        
        /* Current node contribution */
        double sum = current_state[i];
        
        /* Neighbor diffusion: spread to neighbors */
        for (int edge_idx = graph->row_ptr[i]; 
             edge_idx < graph->row_ptr[i + 1]; edge_idx++) {
            int j = graph->col_idx[edge_idx];
            double weight = graph->values[edge_idx];
            sum += diffusion_coeff * weight * current_state[j];
        }
        
        /* Normalize to prevent explosion */
        next_state[i] = sum / denominator;
    }
}

double compute_l2_error(const double *s1, const double *s2, int n) {
    double err = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:err)
    for (int i = 0; i < n; i++) {
        double d = s1[i] - s2[i];
        err += d * d;
    }
    return sqrt(err);
}

/* ============================================================================
 * NEURAL NETWORK SURROGATE MODEL
 * ============================================================================ */

SurrogateModel* create_surrogate_model(int input_sz, int hidden_sz, 
                                       int output_sz) {
    SurrogateModel *m = (SurrogateModel *)malloc(sizeof(SurrogateModel));
    if (!m) return NULL;
    
    m->num_layers = 2;
    m->layers = (NNLayer *)malloc(2 * sizeof(NNLayer));
    if (!m->layers) {
        free(m);
        return NULL;
    }
    
    m->learning_rate = LEARNING_RATE;
    
    /* Layer 1: input -> hidden */
    m->layers[0].input_size = input_sz;
    m->layers[0].output_size = hidden_sz;
    m->layers[0].weights = (double *)malloc(input_sz * hidden_sz * sizeof(double));
    m->layers[0].biases = (double *)calloc(hidden_sz, sizeof(double));
    
    if (!m->layers[0].weights) {
        free(m->layers);
        free(m);
        return NULL;
    }
    
    /* Layer 2: hidden -> output */
    m->layers[1].input_size = hidden_sz;
    m->layers[1].output_size = output_sz;
    m->layers[1].weights = (double *)malloc(hidden_sz * output_sz * sizeof(double));
    m->layers[1].biases = (double *)calloc(output_sz, sizeof(double));
    
    if (!m->layers[1].weights) {
        free(m->layers[0].weights);
        free(m->layers[0].biases);
        free(m->layers);
        free(m);
        return NULL;
    }
    
    /* Xavier initialization */
    double scale1 = sqrt(2.0 / (input_sz + hidden_sz));
    double scale2 = sqrt(2.0 / (hidden_sz + output_sz));
    
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < input_sz * hidden_sz; i++) {
        m->layers[0].weights[i] = (2.0 * rand() / RAND_MAX - 1.0) * scale1;
    }
    
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < hidden_sz * output_sz; i++) {
        m->layers[1].weights[i] = (2.0 * rand() / RAND_MAX - 1.0) * scale2;
    }
    
    return m;
}

void surrogate_forward(const SurrogateModel *m, const double *in,
                       double *hidden, double *out, int batch_sz) {
    if (!m || !in || !hidden || !out) return;
    
    int h_sz = m->layers[0].output_size;
    int i_sz = m->layers[0].input_size;
    int o_sz = m->layers[1].output_size;
    
    /* Layer 1: input -> hidden with ReLU */
    #pragma omp parallel for schedule(guided) collapse(2)
    for (int b = 0; b < batch_sz; b++) {
        for (int h = 0; h < h_sz; h++) {
            double z = m->layers[0].biases[h];
            for (int i = 0; i < i_sz; i++) {
                z += m->layers[0].weights[i * h_sz + h] * in[b * i_sz + i];
            }
            hidden[b * h_sz + h] = fmax(0.0, z);
        }
    }
    
    /* Layer 2: hidden -> output (linear) */
    #pragma omp parallel for schedule(guided) collapse(2)
    for (int b = 0; b < batch_sz; b++) {
        for (int o = 0; o < o_sz; o++) {
            double z = m->layers[1].biases[o];
            for (int h = 0; h < h_sz; h++) {
                z += m->layers[1].weights[h * o_sz + o] * hidden[b * h_sz + h];
            }
            out[b * o_sz + o] = z;
        }
    }
}

void free_surrogate(SurrogateModel *m) {
    if (m) {
        if (m->layers) {
            for (int i = 0; i < m->num_layers; i++) {
                free(m->layers[i].weights);
                free(m->layers[i].biases);
            }
            free(m->layers);
        }
        free(m);
    }
}

/* ============================================================================
 * CHECKPOINTING SYSTEM
 * ============================================================================ */

int create_checkpoint(CheckpointBuffer *buf, int step, const double *state,
                      int num_nodes, double error) {
    if (!buf || !state) return CHECKPOINT_ERROR;
    
    if (buf->num_checkpoints >= buf->capacity) {
        int new_cap = buf->capacity * 2;
        DiffusionCheckpoint *new = (DiffusionCheckpoint *)realloc(
            buf->checkpoints, new_cap * sizeof(DiffusionCheckpoint));
        if (!new) return CHECKPOINT_ERROR;
        buf->checkpoints = new;
        buf->capacity = new_cap;
    }
    
    DiffusionCheckpoint *c = &buf->checkpoints[buf->num_checkpoints];
    c->step = step;
    c->node_values = (double *)malloc(num_nodes * sizeof(double));
    c->total_error = error;
    
    if (!c->node_values) return CHECKPOINT_ERROR;
    
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < num_nodes; i++) {
        c->node_values[i] = state[i];
    }
    
    buf->num_checkpoints++;
    return SUCCESS;
}

void free_checkpoint_buffer(CheckpointBuffer *buf) {
    if (buf) {
        if (buf->checkpoints) {
            for (int i = 0; i < buf->num_checkpoints; i++) {
                free(buf->checkpoints[i].node_values);
            }
            free(buf->checkpoints);
        }
    }
}

/* ============================================================================
 * HYBRID ACCELERATION
 * ============================================================================ */

void hybrid_diffusion_step(ReplicaState *r, double coeff, int step) {
    if (!r || !r->graph) return;
    
    int n = r->graph->num_nodes;
    
    /* Step 1: Full HPC computation */
    compute_laplacian_diffusion_step(r->graph, r->diffusion_state,
                                      r->hybrid_state, coeff, n);
    
    /* Step 2: AI surrogate prediction (if trained) */
    if (step > CHECKPOINT_INTERVAL && r->use_surrogate && r->surrogate) {
        double *hidden = (double *)malloc(HIDDEN_LAYER_SIZE * sizeof(double));
        
        if (hidden) {
            surrogate_forward(r->surrogate, r->diffusion_state,
                             hidden, r->predicted_state, 1);
            
            /* Step 3: Blend HPC and AI results */
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < n; i++) {
                r->hybrid_state[i] = r->hybrid_weight * r->hybrid_state[i] +
                                    (1.0 - r->hybrid_weight) * r->predicted_state[i];
            }
            
            free(hidden);
        }
    }
    
    /* Step 4: Swap states */
    double *tmp = r->diffusion_state;
    r->diffusion_state = r->hybrid_state;
    r->hybrid_state = tmp;
}

/* ============================================================================
 * SURROGATE MODEL TRAINING
 * ============================================================================ */

double train_surrogate(ReplicaState *r, int epochs) {
    if (!r || !r->surrogate) return 0.0;
    
    CheckpointBuffer *b = &r->checkpoints;
    if (b->num_checkpoints < 2) return 0.0;
    
    int n_out = r->graph->num_nodes;
    double *hidden = (double *)malloc(HIDDEN_LAYER_SIZE * sizeof(double));
    double *output = (double *)malloc(n_out * sizeof(double));
    
    if (!hidden || !output) {
        free(hidden);
        free(output);
        return 0.0;
    }
    
    double loss = 0.0;
    
    for (int ep = 0; ep < epochs; ep++) {
        for (int i = 0; i < b->num_checkpoints - 1; i++) {
            surrogate_forward(r->surrogate, b->checkpoints[i].node_values,
                            hidden, output, 1);
            
            #pragma omp parallel for schedule(static) reduction(+:loss)
            for (int j = 0; j < n_out; j++) {
                double d = output[j] - b->checkpoints[i + 1].node_values[j];
                loss += d * d;
            }
        }
    }
    
    free(hidden);
    free(output);
    
    return loss / (b->num_checkpoints - 1);
}

/* ============================================================================
 * SINGLE REPLICA SIMULATION
 * ============================================================================ */

void simulate_replica(int rid, int n_nodes, int n_steps, double coeff) {
    ReplicaState r;
    r.replica_id = rid;
    r.hybrid_weight = 0.7;
    r.use_surrogate = 0;
    r.surrogate = NULL;
    
    /* Create graph */
    r.graph = create_erdos_renyi_graph(n_nodes, 0.1 + 0.01 * rid);
    if (!r.graph) {
        fprintf(stderr, "Failed to create graph for replica %d\n", rid);
        return;
    }
    
    /* Allocate state arrays */
    r.diffusion_state = (double *)malloc(n_nodes * sizeof(double));
    r.predicted_state = (double *)malloc(n_nodes * sizeof(double));
    r.hybrid_state = (double *)malloc(n_nodes * sizeof(double));
    
    if (!r.diffusion_state || !r.predicted_state || !r.hybrid_state) {
        fprintf(stderr, "Memory allocation failed for replica %d\n", rid);
        free(r.diffusion_state);
        free(r.predicted_state);
        free(r.hybrid_state);
        free_graph(r.graph);
        return;
    }
    
    /* Initialize state */
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n_nodes; i++) {
        r.diffusion_state[i] = (i == 0) ? 1.0 : 0.0;
        r.predicted_state[i] = 0.0;
        r.hybrid_state[i] = 0.0;
    }
    
    /* Create surrogate model */
    r.surrogate = create_surrogate_model(n_nodes, HIDDEN_LAYER_SIZE, n_nodes);
    if (!r.surrogate) {
        fprintf(stderr, "Failed to create surrogate model for replica %d\n", rid);
        free(r.diffusion_state);
        free(r.predicted_state);
        free(r.hybrid_state);
        free_graph(r.graph);
        return;
    }
    
    /* Initialize checkpoint buffer */
    r.checkpoints.checkpoints = (DiffusionCheckpoint *)malloc(
        10 * sizeof(DiffusionCheckpoint));
    r.checkpoints.capacity = 10;
    r.checkpoints.num_checkpoints = 0;
    
    if (!r.checkpoints.checkpoints) {
        fprintf(stderr, "Checkpoint buffer allocation failed for replica %d\n", rid);
        free_surrogate(r.surrogate);
        free(r.diffusion_state);
        free(r.predicted_state);
        free(r.hybrid_state);
        free_graph(r.graph);
        return;
    }
    
    /* Main simulation loop */
    for (int step = 0; step < n_steps; step++) {
        hybrid_diffusion_step(&r, coeff, step);
        
        if (step % CHECKPOINT_INTERVAL == 0) {
            double err = compute_l2_error(r.diffusion_state, 
                                         r.predicted_state, n_nodes);
            create_checkpoint(&r.checkpoints, step, r.diffusion_state, 
                            n_nodes, err);
            
            /* DEBUG: Print energy at each checkpoint */
            if (rid == 0) {  /* Print only from replica 0 to avoid spam */
                double checkpoint_energy = 0.0;
                for (int i = 0; i < n_nodes; i++) {
                    checkpoint_energy += r.diffusion_state[i] * r.diffusion_state[i];
                }
                checkpoint_energy = sqrt(checkpoint_energy);
                fprintf(stderr, "  Replica 0, Step %d: Energy = %.10f\n", step, checkpoint_energy);
            }
            
            if (r.checkpoints.num_checkpoints >= 5) {
                r.use_surrogate = 1;
                train_surrogate(&r, NUM_EPOCHS);
            }
        }
        
        if (step > n_steps / 2) {
            r.hybrid_weight = 0.5;
        }
    }
    
    /* Compute final energy */
    double energy = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:energy)
    for (int i = 0; i < n_nodes; i++) {
        energy += r.diffusion_state[i] * r.diffusion_state[i];
    }
    
    #pragma omp critical
    {
        printf("Replica %d: Nodes=%d, Energy=%.6f, Checkpoints=%d, "
               "Surrogate=%d\n",
               rid, n_nodes, sqrt(energy), 
               r.checkpoints.num_checkpoints, r.use_surrogate);
    }
    
    /* Cleanup */
    free_checkpoint_buffer(&r.checkpoints);
    free_surrogate(r.surrogate);
    free(r.diffusion_state);
    free(r.predicted_state);
    free(r.hybrid_state);
    free_graph(r.graph);
}

/* ============================================================================
 * PARALLEL ORCHESTRATION
 * ============================================================================ */

void run_simulation(int n_replicas, int n_nodes, int n_steps, double coeff) {
    printf("\n========================================================\n");
    printf("AI-HPC Hybrid: Graph Diffusion with Checkpointing\n");
    printf("========================================================\n");
    printf("Replicas: %d | Nodes: %d | Steps: %d\n", n_replicas, n_nodes, 
           n_steps);
    printf("Checkpoint Interval: %d steps\n", CHECKPOINT_INTERVAL);
    printf("========================================================\n\n");
    
    double t_start = omp_get_wtime();
    
    #pragma omp parallel for schedule(dynamic) num_threads(n_replicas)
    for (int r = 0; r < n_replicas; r++) {
        simulate_replica(r, n_nodes, n_steps, coeff);
    }
    
    double t_end = omp_get_wtime();
    
    printf("\n========================================================\n");
    printf("Total Execution Time: %.3f seconds\n", t_end - t_start);
    printf("========================================================\n\n");
}

/* ============================================================================
 * MAIN ENTRY POINT
 * ============================================================================ */

int main(int argc, char *argv[]) {
    int n_replicas = NUM_REPLICAS;
    int n_nodes = 100;
    int n_steps = NUM_DIFFUSION_STEPS;
    double coeff = 0.01;
    
    if (argc > 1) n_replicas = atoi(argv[1]);
    if (argc > 2) n_nodes = atoi(argv[2]);
    if (argc > 3) n_steps = atoi(argv[3]);
    if (argc > 4) coeff = atof(argv[4]);
    
    if (n_replicas <= 0 || n_nodes <= 0 || n_steps <= 0) {
        fprintf(stderr, "Usage: %s [replicas] [nodes] [steps] [coeff]\n", 
                argv[0]);
        fprintf(stderr, "Example: %s 8 100 1000 0.01\n", argv[0]);
        return 1;
    }
    
    omp_set_num_threads(n_replicas);
    
    run_simulation(n_replicas, n_nodes, n_steps, coeff);
    
    return SUCCESS;
}
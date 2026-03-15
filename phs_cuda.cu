/*
 * =============================================================================
 * CUDA PHS v5 — Correct + Fast
 * Based on: Zhang, Kihara & Skolnick, Proteins 48:192-201 (2002)
 *
 * Build:
 *   nvcc -O3 -arch=sm_75 -lcurand phs_cuda.cu -o phs_cuda
 * Run:
 *   ./phs_cuda [N_residues] [N_replicas] [N_sweeps] [N_swap]
 *
 * ROOT CAUSE OF v4 REGRESSION:
 *   v4 ran 1 MC chain per block (128 threads just evaluated energy).
 *   This reduced phase-space exploration 128x → worse Emin (-327 vs -384).
 *
 * v5 DESIGN: Keep 128 independent chains (v3 correctness) but fix the
 *   memory spill that made v3 slow.
 *
 *   KEY INSIGHT: Instead of each thread holding px[256] in local memory
 *   (which spills to L2), we use a SMALLER block of 32 threads so that
 *   32 × 3 × 100 × 4B = 38.4 KB fits within shared memory, giving each
 *   of the 32 threads its own coord slice in fast shared memory.
 *   We launch MORE blocks (N_REP × warps_per_block) to compensate.
 *
 *   ALTERNATIVE USED HERE: Tiled shared memory.
 *   - Block = 32 threads (1 warp), each thread = 1 independent MC chain
 *   - Each thread's coords stored in a 32-chain × N tile in shared memory
 *   - 32 chains × 100 residues × 3 coords × 4B = 38.4 KB < 48 KB limit
 *   - All 32 chains run in lockstep (no __syncthreads needed within warp)
 *   - Grid = N_REP blocks, each block has 32 independent Markov chains
 * =============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include <curand_kernel.h>

#define DEFAULT_N_RES     100
#define DEFAULT_N_REP      40
#define DEFAULT_N_SWEEPS  800
#define DEFAULT_N_SWAP    300
#define T_LOW     0.30f
#define T_HIGH    1.30f
#define LJ_EPS    1.0f
#define DELTA_MAX 0.5f

/* 32 threads = 1 warp: no __syncthreads needed, warp executes in lockstep */
#define BDX 32

#define CUDA_CHECK(call)                                                       \
    do { cudaError_t _e=(call);                                                \
         if(_e!=cudaSuccess){                                                  \
             fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,              \
                     cudaGetErrorString(_e)); exit(1); } } while(0)

/* ── device potentials ──────────────────────────────────────────────────── */
__device__ __forceinline__ float
ljPair(float dx, float dy, float dz)
{
    float r2  = fmaxf(dx*dx + dy*dy + dz*dz, 0.25f);
    float ir2 = __frcp_rn(r2);
    float ir6 = ir2*ir2*ir2;
    return 4.0f * ir6 * (ir6 - 1.0f);
}

__device__ __forceinline__ float
bondE(float dx, float dy, float dz)
{
    float dr = __fsqrt_rn(dx*dx + dy*dy + dz*dz) - 1.0f;
    return 50.0f * dr * dr;
}

/*
 * deltaEnergy for ONE thread's private chain.
 * Coords stored in shared memory tile: sx[tid][i], sy[tid][i], sz[tid][i]
 * Accessed as sx[tid*N + i] — each thread has a contiguous N-float slice.
 * No inter-thread communication needed (each chain is independent).
 */
__device__ float
deltaEnergy(const float* myX, const float* myY, const float* myZ,
            int N, int a,
            float ox, float oy, float oz,
            float nx, float ny, float nz)
{
    float dE = 0.0f;
    for (int j = 0; j < N; j++) {
        if (j == a) continue;
        float xj = myX[j], yj = myY[j], zj = myZ[j];
        dE += ljPair(nx-xj, ny-yj, nz-zj)
            - ljPair(ox-xj, oy-yj, oz-zj);
    }
    if (a > 0) {
        dE += bondE(nx-myX[a-1], ny-myY[a-1], nz-myZ[a-1])
            - bondE(ox-myX[a-1], oy-myY[a-1], oz-myZ[a-1]);
    }
    if (a < N-1) {
        dE += bondE(nx-myX[a+1], ny-myY[a+1], nz-myZ[a+1])
            - bondE(ox-myX[a+1], oy-myY[a+1], oz-myZ[a+1]);
    }
    return dE;
}

__device__ float
fullEnergy(const float* myX, const float* myY, const float* myZ, int N)
{
    float e = 0.0f;
    for (int i = 0; i < N-1; i++) {
        float xi=myX[i], yi=myY[i], zi=myZ[i];
        e += bondE(xi-myX[i+1], yi-myY[i+1], zi-myZ[i+1]);
        for (int j=i+1; j<N; j++)
            e += ljPair(xi-myX[j], yi-myY[j], zi-myZ[j]);
    }
    return e;
}

__device__ __forceinline__ float
phsWeight(float dE, float beta)
{
    if (dE <= 0.0f) return 1.0f;
    return __expf(-beta * asinhf(dE));
}

/* ── RNG init ───────────────────────────────────────────────────────────── */
__global__ void
initRng(curandState* states, unsigned long long seed, int total)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total)
        curand_init(seed, (unsigned long long)idx, 0, &states[idx]);
}

/* ═══════════════════════════════════════════════════════════════════════════
 *  KERNEL — PHS EPOCH v5
 *
 *  Grid  : N_REP blocks
 *  Block : 32 threads (1 warp)
 *
 *  Shared memory layout (per block, 32 independent chains):
 *    sx[32][N_RES]  =  32 × 100 × 4B = 12800 B
 *    sy[32][N_RES]  =  12800 B
 *    sz[32][N_RES]  =  12800 B
 *    Total          =  38400 B  < 48 KB limit
 *
 *  Each thread (tid 0..31) owns row tid of each array:
 *    myX = sx + tid*N,  myY = sy + tid*N,  myZ = sz + tid*N
 *
 *  Because BDX=32 (one warp), all threads execute in lockstep.
 *  No __syncthreads() is needed within the MC loop.
 *  Warp-level shuffle used for argmin at end of epoch.
 * ═══════════════════════════════════════════════════════════════════════════ */
__launch_bounds__(32, 8)
__global__ void
phsEpochKernel(float* __restrict__ gX,
               float* __restrict__ gY,
               float* __restrict__ gZ,
               float* __restrict__ gE,
               float* __restrict__ gEmin,
               const float* __restrict__ betas,
               int N, int NSWAP,
               curandState* __restrict__ rng)
{
    extern __shared__ float smem[];
    /* Each thread gets a contiguous slice of length N in shared memory */
    float* sx = smem;                /* sx[tid*N .. tid*N+N-1] */
    float* sy = smem +   BDX*N;
    float* sz = smem + 2*BDX*N;

    int rep  = blockIdx.x;
    int tid  = threadIdx.x;         /* 0..31 */
    int gIdx = rep * BDX + tid;
    int base = rep * N;

    float beta = betas[rep];

    /* Pointers to THIS thread's coord slice in shared memory */
    float* myX = sx + tid*N;
    float* myY = sy + tid*N;
    float* myZ = sz + tid*N;

    /* Load starting coords from global memory into shared slice.
     * All 32 threads load the SAME starting conformation; they will
     * diverge immediately once each thread uses its own RNG stream.   */
    for (int i = 0; i < N; i++) {
        myX[i] = gX[base + i];
        myY[i] = gY[base + i];
        myZ[i] = gZ[base + i];
    }
    /* No __syncthreads() needed — single warp */

    curandState localRng = rng[gIdx];

    /* Full energy once per epoch */
    float E0   = fullEnergy(myX, myY, myZ, N);
    float Emin = gEmin[rep];

    /* ── NSWAP independent MC steps per thread ──────────────────────── */
    for (int step = 0; step < NSWAP; step++) {

        int a = (int)(curand_uniform(&localRng) * N);
        if (a >= N) a = N-1;

        float ox = myX[a], oy = myY[a], oz = myZ[a];
        float nx = ox + (curand_uniform(&localRng)-0.5f)*2.0f*DELTA_MAX;
        float ny = oy + (curand_uniform(&localRng)-0.5f)*2.0f*DELTA_MAX;
        float nz = oz + (curand_uniform(&localRng)-0.5f)*2.0f*DELTA_MAX;

        float dE = deltaEnergy(myX, myY, myZ, N, a,
                               ox, oy, oz, nx, ny, nz);

        if (curand_uniform(&localRng) < phsWeight(dE, beta)) {
            myX[a] = nx; myY[a] = ny; myZ[a] = nz;
            E0 += dE;
            if (E0 < Emin) Emin = E0;
        }
    }

    rng[gIdx] = localRng;

    /* ── warp argmin: find thread with lowest E0 ────────────────────── */
    float bestE = E0;
    int   bestT = tid;

    /* Shuffle-based reduction over 32 lanes */
    for (int off = 16; off > 0; off >>= 1) {
        float  otherE = __shfl_down_sync(0xffffffff, bestE, off);
        int    otherT = __shfl_down_sync(0xffffffff, bestT, off);
        if (otherE < bestE) { bestE = otherE; bestT = otherT; }
    }
    /* Lane 0 now holds the global best */
    bestE = __shfl_sync(0xffffffff, bestE, 0);
    bestT = __shfl_sync(0xffffffff, bestT, 0);

    /* Thread 0 writes energy */
    if (tid == 0) {
        gE[rep]    = bestE;
        gEmin[rep] = fminf(gEmin[rep], bestE);
    }

    /* Best thread writes its coords back to global memory */
    if (tid == bestT) {
        for (int i = 0; i < N; i++) {
            gX[base+i] = myX[i];
            gY[base+i] = myY[i];
            gZ[base+i] = myZ[i];
        }
    }
}

/* ── swap kernel (unchanged) ────────────────────────────────────────────── */
__global__ void
swapKernel(float* __restrict__ gE,
           float* __restrict__ gX,
           float* __restrict__ gY,
           float* __restrict__ gZ,
           const float* __restrict__ betas,
           int N_REP, int N, int pairOffset,
           curandState* __restrict__ rng)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int i = 2*t + pairOffset, j = i+1;
    if (j >= N_REP) return;

    float logP = (betas[i]-betas[j]) * (gE[i]-gE[j]);
    if (curand_uniform(&rng[i]) < (logP>=0.f ? 1.f : __expf(logP))) {
        float tmp = gE[i]; gE[i] = gE[j]; gE[j] = tmp;
        int bi=i*N, bj=j*N;
        for (int k=0; k<N; k++) {
            tmp=gX[bi+k]; gX[bi+k]=gX[bj+k]; gX[bj+k]=tmp;
            tmp=gY[bi+k]; gY[bi+k]=gY[bj+k]; gY[bj+k]=tmp;
            tmp=gZ[bi+k]; gZ[bi+k]=gZ[bj+k]; gZ[bj+k]=tmp;
        }
    }
}

/* ── host ───────────────────────────────────────────────────────────────── */
static void initChain(float* x, float* y, float* z, int N, int seed)
{
    srand(seed);
    x[0]=y[0]=z[0]=0.f;
    for (int i=1; i<N; i++) {
        float phi   = ((float)rand()/RAND_MAX)*6.2831853f;
        float costh = ((float)rand()/RAND_MAX)*2.f-1.f;
        float sinth = sqrtf(fmaxf(0.f,1.f-costh*costh));
        x[i]=x[i-1]+sinth*cosf(phi);
        y[i]=y[i-1]+sinth*sinf(phi);
        z[i]=z[i-1]+costh;
    }
}

int main(int argc, char* argv[])
{
    int N_RES    = (argc>1)?atoi(argv[1]):DEFAULT_N_RES;
    int N_REP    = (argc>2)?atoi(argv[2]):DEFAULT_N_REP;
    int N_SWEEPS = (argc>3)?atoi(argv[3]):DEFAULT_N_SWEEPS;
    int N_SWAP   = (argc>4)?atoi(argv[4]):DEFAULT_N_SWAP;

    printf("══════════════════════════════════════════════════════════\n");
    printf("  CUDA PHS v5 (Correct + Fast) — Zhang et al. 2002\n");
    printf("  N_RES=%d  N_REP=%d  N_SWEEPS=%d  N_SWAP=%d\n",
           N_RES, N_REP, N_SWEEPS, N_SWAP);
    printf("  %d independent chains/block in shared memory\n", BDX);
    printf("══════════════════════════════════════════════════════════\n\n");

    int dev; cudaGetDevice(&dev);
    cudaDeviceProp prop; cudaGetDeviceProperties(&prop, dev);
    printf("GPU : %s  |  SMs : %d  |  Shared/block : %zu KB\n\n",
           prop.name, prop.multiProcessorCount, prop.sharedMemPerBlock/1024);

    size_t smBytes = 3 * BDX * N_RES * sizeof(float);
    printf("Shared mem per block : %zu B  (limit %zu B)\n\n",
           smBytes, prop.sharedMemPerBlock);
    if (smBytes > prop.sharedMemPerBlock) {
        fprintf(stderr,"Shared mem overflow. Reduce N_RES or BDX.\n");
        return 1;
    }

    /* temperature ladder */
    float* hBetas = (float*)malloc(N_REP*sizeof(float));
    float bLo=1.f/T_HIGH, bHi=1.f/T_LOW;
    for (int r=0; r<N_REP; r++) {
        float f=(N_REP>1)?(float)r/(N_REP-1):0.f;
        hBetas[r]=bLo+f*(bHi-bLo);
    }

    int total=N_REP*N_RES;
    float *hX=(float*)malloc(total*4),*hY=(float*)malloc(total*4),
          *hZ=(float*)malloc(total*4);
    float *hE=(float*)malloc(N_REP*4),*hEmin=(float*)malloc(N_REP*4);

    float *bx=(float*)malloc(N_RES*4),*by=(float*)malloc(N_RES*4),
          *bz=(float*)malloc(N_RES*4);
    initChain(bx,by,bz,N_RES,42);
    for (int r=0; r<N_REP; r++) {
        for (int i=0; i<N_RES; i++) {
            hX[r*N_RES+i]=bx[i]; hY[r*N_RES+i]=by[i]; hZ[r*N_RES+i]=bz[i];
        }
        hE[r]=1e30f; hEmin[r]=1e30f;
    }
    free(bx); free(by); free(bz);

    float *dX,*dY,*dZ,*dE,*dEmin,*dBetas;
    curandState *dRng;
    CUDA_CHECK(cudaMalloc(&dX,    total*4));
    CUDA_CHECK(cudaMalloc(&dY,    total*4));
    CUDA_CHECK(cudaMalloc(&dZ,    total*4));
    CUDA_CHECK(cudaMalloc(&dE,    N_REP*4));
    CUDA_CHECK(cudaMalloc(&dEmin, N_REP*4));
    CUDA_CHECK(cudaMalloc(&dBetas,N_REP*4));

    int totalRng = N_REP*BDX;
    CUDA_CHECK(cudaMalloc(&dRng, totalRng*sizeof(curandState)));

    CUDA_CHECK(cudaMemcpy(dX,    hX,    total*4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dY,    hY,    total*4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dZ,    hZ,    total*4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dE,    hE,    N_REP*4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dEmin, hEmin, N_REP*4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dBetas,hBetas,N_REP*4, cudaMemcpyHostToDevice));

    initRng<<<(totalRng+255)/256,256>>>(dRng,98765ULL,totalRng);
    CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());

    int swT=16;
    int evB=(N_REP/2+swT-1)/swT, odB=((N_REP-1)/2+swT-1)/swT;

    printf("%-8s  %-14s  %-14s  %-14s\n","Epoch","E_cold","E_hot","Emin_global");
    printf("──────────────────────────────────────────────────────────\n");

    cudaEvent_t t0,t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    cudaEventRecord(t0);

    float globalEmin=1e30f;

    for (int epoch=0; epoch<N_SWEEPS; epoch++) {

        phsEpochKernel<<<N_REP, BDX, smBytes>>>(
            dX,dY,dZ,dE,dEmin,dBetas,N_RES,N_SWAP,dRng);
        CUDA_CHECK(cudaGetLastError());

        swapKernel<<<evB,swT>>>(dE,dX,dY,dZ,dBetas,N_REP,N_RES,0,dRng);
        CUDA_CHECK(cudaGetLastError());
        swapKernel<<<odB,swT>>>(dE,dX,dY,dZ,dBetas,N_REP,N_RES,1,dRng);
        CUDA_CHECK(cudaGetLastError());

        if (epoch%50==0 || epoch==N_SWEEPS-1) {
            CUDA_CHECK(cudaMemcpy(hE,   dE,   N_REP*4,cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hEmin,dEmin,N_REP*4,cudaMemcpyDeviceToHost));
            for (int r=0; r<N_REP; r++)
                if (hEmin[r]<globalEmin) globalEmin=hEmin[r];
            printf("%-8d  %-14.3f  %-14.3f  %-14.3f\n",
                   epoch,hE[N_REP-1],hE[0],globalEmin);
        }
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEventRecord(t1); cudaEventSynchronize(t1);
    float ms=0.f; cudaEventElapsedTime(&ms,t0,t1);

    printf("──────────────────────────────────────────────────────────\n");
    printf("\n=== RESULTS ===\n");
    printf("Global minimum energy  : %.4f\n", globalEmin);
    printf("Wall time              : %.2f ms  (%.3f s)\n", ms, ms/1000.f);
    printf("MC throughput          : %.2e steps/s\n",
           (double)N_SWEEPS*N_SWAP*N_REP*BDX/(ms/1000.0));
    printf("Speedup vs v2 (313s)   : ~%.1fx\n", 313000.f/ms);
    printf("Speedup vs v3 ( 14s)   : ~%.1fx\n", 14245.f/ms);

    cudaFree(dX);cudaFree(dY);cudaFree(dZ);
    cudaFree(dE);cudaFree(dEmin);cudaFree(dBetas);cudaFree(dRng);
    free(hX);free(hY);free(hZ);free(hE);free(hEmin);free(hBetas);
    cudaEventDestroy(t0);cudaEventDestroy(t1);

    printf("\nDone.\n");
    return 0;
}

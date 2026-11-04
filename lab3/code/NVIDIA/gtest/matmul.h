#pragma once
#include "cuda_support.hpp"
#include <cstddef>
#include <stdexcept>
#include <string>
#ifndef LAB3_ENABLE_WMMA
#define LAB3_ENABLE_WMMA 0
#endif

// STUDENT FILE. Implement the three mandatory stages here.
// A(m,k), B(k,n), C(m,n): contiguous COLUMN-MAJOR arrays.
// Required result: C = alpha*A*B + beta*C_initial.
// A,B must not be modified. beta==0: do not read old C (it may contain NaN).
// Preserve vector sizes, function names, argument order and return types.
// LaunchConfig was added to expose tile and per-thread output size to experiments.
// Launch kernels in CUDA default stream; the runner measures that stream.
// Do NOT call cuBLAS, Thrust GEMM, CUB or another ready GEMM in these functions.
// thrust::device_vector and raw_pointer_cast may be used for storage/pointers.
// After enqueueing your kernels, check cudaGetLastError() and return CUBLAS_STATUS_SUCCESS.
// Do not add a device synchronize in these wrappers; the caller synchronizes.
// Helper kernels can be defined above the relevant function or in an included local header.
//
// Indexing used by every kernel below (column-major, lda=m, ldb=k, ldc=m):
//   A(row, p)   = A[(size_t)row + (size_t)p * m]
//   B(p, col)   = B[(size_t)p + (size_t)col * k]
//   C(row, col) = C[(size_t)row + (size_t)col * m]

namespace lab3_student {

inline void check_launch(cudaError_t error, const char* kernel) {
    if (error != cudaSuccess)
        throw std::runtime_error(std::string(kernel) + ": " +
                                 cudaGetErrorString(error));
}

// ---------------------------------------------------------------------------
// Stage 1. Naive GEMM.
// One thread owns one element of C. threadIdx.x is the row, threadIdx.y is the
// column, so neighbouring threads read neighbouring rows of A (coalesced).
// ---------------------------------------------------------------------------
template <int TILE>
__global__ void gemm_naive_kernel(const float* __restrict__ A,
                                  const float* __restrict__ B,
                                  float* __restrict__ C,
                                  int m, int n, int k,
                                  float alpha, float beta) {
    const int row = blockIdx.x * TILE + threadIdx.x;
    const int col = blockIdx.y * TILE + threadIdx.y;
    if (row >= m || col >= n) return;

    const float* a = A + row;
    const float* b = B + static_cast<std::size_t>(col) * k;
    float sum = 0.0f;
    for (int p = 0; p < k; ++p)
        sum = fmaf(a[static_cast<std::size_t>(p) * m], b[p], sum);

    float value = alpha * sum;
    if (beta != 0.0f)
        value = fmaf(beta, C[static_cast<std::size_t>(col) * m + row], value);
    C[static_cast<std::size_t>(col) * m + row] = value;
}

// ---------------------------------------------------------------------------
// Stage 2. Tiled GEMM with shared memory.
// A block owns a TILE x TILE tile of C. The K loop is split into chunks of
// TILE; the block cooperatively loads the two input tiles and reuses them for
// all TILE*TILE outputs. Two barriers protect the shared buffers.
// ---------------------------------------------------------------------------
template <int TILE>
__global__ void gemm_tiled_kernel(const float* __restrict__ A,
                                  const float* __restrict__ B,
                                  float* __restrict__ C,
                                  int m, int n, int k,
                                  float alpha, float beta) {
    __shared__ float As[TILE * TILE];
    __shared__ float Bs[TILE * TILE];

    const int tx = threadIdx.x;   // local row
    const int ty = threadIdx.y;   // local column
    const int row0 = blockIdx.x * TILE;
    const int col0 = blockIdx.y * TILE;

    const int a_row = row0 + tx;
    const int b_col = col0 + ty;
    float sum = 0.0f;

    for (int p0 = 0; p0 < k; p0 += TILE) {
        // A tile: element (row = tx, p = ty). Shared layout [row + p*TILE].
        const int a_p = p0 + ty;
        As[tx + ty * TILE] =
            (a_row < m && a_p < k)
                ? A[static_cast<std::size_t>(a_row) +
                    static_cast<std::size_t>(a_p) * m]
                : 0.0f;
        // B tile: element (p = tx, col = ty). Shared layout [p + col*TILE].
        const int b_p = p0 + tx;
        Bs[tx + ty * TILE] =
            (b_p < k && b_col < n)
                ? B[static_cast<std::size_t>(b_p) +
                    static_cast<std::size_t>(b_col) * k]
                : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < TILE; ++t)
            sum = fmaf(As[tx + t * TILE], Bs[t + ty * TILE], sum);
        __syncthreads();
    }

    if (a_row < m && b_col < n) {
        const std::size_t index =
            static_cast<std::size_t>(a_row) + static_cast<std::size_t>(b_col) * m;
        float value = alpha * sum;
        if (beta != 0.0f) value = fmaf(beta, C[index], value);
        C[index] = value;
    }
}

// ---------------------------------------------------------------------------
// Stage 3. Register blocking.
// A block still owns a TILE x TILE tile of C, but one thread accumulates
// RM x RN outputs in registers. The block therefore has TILE/RM threads along
// rows and TILE/RN threads along columns; every thread loads several elements
// of each shared tile. One loaded A value is reused RN times and one B value
// RM times, which raises arithmetic intensity at the cost of registers.
// ---------------------------------------------------------------------------
template <int TILE, int RM, int RN>
__global__ void gemm_registers_kernel(const float* __restrict__ A,
                                      const float* __restrict__ B,
                                      float* __restrict__ C,
                                      int m, int n, int k,
                                      float alpha, float beta) {
    static_assert(TILE % RM == 0 && TILE % RN == 0,
                  "register tile must divide the output tile");
    constexpr int BX = TILE / RM;
    constexpr int BY = TILE / RN;
    constexpr int THREADS = BX * BY;
    static_assert(THREADS > 0, "empty thread block");

    __shared__ float As[TILE * TILE];
    __shared__ float Bs[TILE * TILE];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * BX + tx;
    const int row0 = blockIdx.x * TILE;
    const int col0 = blockIdx.y * TILE;

    float acc[RM][RN];
    #pragma unroll
    for (int i = 0; i < RM; ++i)
        #pragma unroll
        for (int j = 0; j < RN; ++j) acc[i][j] = 0.0f;

    for (int p0 = 0; p0 < k; p0 += TILE) {
        // Cooperative load: flat index walks both shared tiles; the number of
        // threads is smaller than TILE*TILE, so each thread loads several items.
        for (int index = tid; index < TILE * TILE; index += THREADS) {
            const int local_row = index % TILE;
            const int local_p = index / TILE;

            const int a_row = row0 + local_row;
            const int a_p = p0 + local_p;
            As[index] = (a_row < m && a_p < k)
                            ? A[static_cast<std::size_t>(a_row) +
                                static_cast<std::size_t>(a_p) * m]
                            : 0.0f;

            // For B the flat index means (p = row, col = column).
            const int b_p = p0 + local_row;
            const int b_col = col0 + local_p;
            Bs[index] = (b_p < k && b_col < n)
                            ? B[static_cast<std::size_t>(b_p) +
                                static_cast<std::size_t>(b_col) * k]
                            : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < TILE; ++p) {
            float a[RM];
            float b[RN];
            #pragma unroll
            for (int i = 0; i < RM; ++i)
                a[i] = As[(tx * RM + i) + p * TILE];
            #pragma unroll
            for (int j = 0; j < RN; ++j)
                b[j] = Bs[p + (ty * RN + j) * TILE];
            #pragma unroll
            for (int i = 0; i < RM; ++i)
                #pragma unroll
                for (int j = 0; j < RN; ++j)
                    acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < RM; ++i) {
        const int row = row0 + tx * RM + i;
        if (row >= m) continue;
        #pragma unroll
        for (int j = 0; j < RN; ++j) {
            const int col = col0 + ty * RN + j;
            if (col >= n) continue;
            const std::size_t index =
                static_cast<std::size_t>(row) + static_cast<std::size_t>(col) * m;
            float value = alpha * acc[i][j];
            if (beta != 0.0f) value = fmaf(beta, C[index], value);
            C[index] = value;
        }
    }
}

}  // namespace lab3_student

// One thread computes one C element; read A,B from global memory.
inline cublasStatus_t RunGPUImplNaive(
    thrust::device_vector<float>& A, thrust::device_vector<float>& B,
    thrust::device_vector<float>& C, int m, int n, int k,
    float alpha, float beta, const lab3::LaunchConfig& launch = {})
{
    const int tile = launch.tile;
    const dim3 block(tile, tile);
    const dim3 grid((m + tile - 1) / tile, (n + tile - 1) / tile);
    const float* a = lab3::ptr(A);
    const float* b = lab3::ptr(B);
    float* c = lab3::ptr(C);
    switch (tile) {
        case 8:
            lab3_student::gemm_naive_kernel<8><<<grid, block>>>(
                a, b, c, m, n, k, alpha, beta);
            break;
        case 16:
            lab3_student::gemm_naive_kernel<16><<<grid, block>>>(
                a, b, c, m, n, k, alpha, beta);
            break;
        case 32:
            lab3_student::gemm_naive_kernel<32><<<grid, block>>>(
                a, b, c, m, n, k, alpha, beta);
            break;
        default:
            throw std::invalid_argument("tile must be 8, 16 or 32");
    }
    lab3_student::check_launch(cudaGetLastError(), "gemm_naive_kernel");
    return CUBLAS_STATUS_SUCCESS;
}

// Cooperatively load two tiles, synchronize, accumulate and handle boundary tiles.
inline cublasStatus_t RunGPUImplLDS(
    thrust::device_vector<float>& A, thrust::device_vector<float>& B,
    thrust::device_vector<float>& C, int m, int n, int k,
    float alpha, float beta, const lab3::LaunchConfig& launch = {})
{
    const int tile = launch.tile;
    const dim3 block(tile, tile);
    const dim3 grid((m + tile - 1) / tile, (n + tile - 1) / tile);
    const float* a = lab3::ptr(A);
    const float* b = lab3::ptr(B);
    float* c = lab3::ptr(C);
    switch (tile) {
        case 8:
            lab3_student::gemm_tiled_kernel<8><<<grid, block>>>(
                a, b, c, m, n, k, alpha, beta);
            break;
        case 16:
            lab3_student::gemm_tiled_kernel<16><<<grid, block>>>(
                a, b, c, m, n, k, alpha, beta);
            break;
        case 32:
            lab3_student::gemm_tiled_kernel<32><<<grid, block>>>(
                a, b, c, m, n, k, alpha, beta);
            break;
        default:
            throw std::invalid_argument("tile must be 8, 16 or 32");
    }
    lab3_student::check_launch(cudaGetLastError(), "gemm_tiled_kernel");
    return CUBLAS_STATUS_SUCCESS;
}

// One thread accumulates reg_m x reg_n outputs in registers, reusing tiled inputs.
inline cublasStatus_t RunGPUImplRegisters(
    thrust::device_vector<float>& A, thrust::device_vector<float>& B,
    thrust::device_vector<float>& C, int m, int n, int k,
    float alpha, float beta, const lab3::LaunchConfig& launch = {})
{
    const int tile = launch.tile;
    const int rm = launch.reg_m;
    const int rn = launch.reg_n;
    const float* a = lab3::ptr(A);
    const float* b = lab3::ptr(B);
    float* c = lab3::ptr(C);

    // Every supported (tile, reg_m, reg_n) combination has one compile-time
    // specialisation so the accumulators stay in registers.
#define LAB3_LAUNCH_REGISTERS(T, RM, RN)                                      \
    do {                                                                      \
        const dim3 block((T) / (RM), (T) / (RN));                             \
        const dim3 grid((m + (T) - 1) / (T), (n + (T) - 1) / (T));            \
        lab3_student::gemm_registers_kernel<T, RM, RN><<<grid, block>>>(      \
            a, b, c, m, n, k, alpha, beta);                                   \
    } while (false)

#define LAB3_SWITCH_REGISTERS(T)                                              \
    do {                                                                      \
        if (rm == 1 && rn == 1) LAB3_LAUNCH_REGISTERS(T, 1, 1);               \
        else if (rm == 1 && rn == 2) LAB3_LAUNCH_REGISTERS(T, 1, 2);          \
        else if (rm == 1 && rn == 4) LAB3_LAUNCH_REGISTERS(T, 1, 4);          \
        else if (rm == 2 && rn == 1) LAB3_LAUNCH_REGISTERS(T, 2, 1);          \
        else if (rm == 2 && rn == 2) LAB3_LAUNCH_REGISTERS(T, 2, 2);          \
        else if (rm == 2 && rn == 4) LAB3_LAUNCH_REGISTERS(T, 2, 4);          \
        else if (rm == 4 && rn == 1) LAB3_LAUNCH_REGISTERS(T, 4, 1);          \
        else if (rm == 4 && rn == 2) LAB3_LAUNCH_REGISTERS(T, 4, 2);          \
        else if (rm == 4 && rn == 4) LAB3_LAUNCH_REGISTERS(T, 4, 4);          \
        else throw std::invalid_argument("reg_m and reg_n must be 1, 2 or 4"); \
    } while (false)

    switch (tile) {
        case 8:  LAB3_SWITCH_REGISTERS(8);  break;
        case 16: LAB3_SWITCH_REGISTERS(16); break;
        case 32: LAB3_SWITCH_REGISTERS(32); break;
        default: throw std::invalid_argument("tile must be 8, 16 or 32");
    }
#undef LAB3_SWITCH_REGISTERS
#undef LAB3_LAUNCH_REGISTERS

    lab3_student::check_launch(cudaGetLastError(), "gemm_registers_kernel");
    return CUBLAS_STATUS_SUCCESS;
}

#if LAB3_ENABLE_WMMA
// OPTIONAL (*): FP16 inputs + FP32 accumulation, WMMA; see task/TASK.md.
// Not exercised on the Maxwell GPU used for this report (no sm_70+ Tensor Core
// / FP16 WMMA support), therefore it intentionally remains unimplemented.
inline cublasStatus_t RunGPUImplTensorCore(
    thrust::device_vector<float>& A, thrust::device_vector<float>& B,
    thrust::device_vector<float>& C, int m, int n, int k,
    float alpha, float beta, const lab3::LaunchConfig& launch = {})
{
    (void)A; (void)B; (void)C; (void)m; (void)n; (void)k;
    (void)alpha; (void)beta; (void)launch;
    throw std::logic_error("Optional WMMA is not available on this GPU");
}

#endif

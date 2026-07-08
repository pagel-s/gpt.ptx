#include <mma.h>
#include <cuda_bf16.h>
using namespace nvcuda::wmma;

// Tiled shared-memory version of matmul_transb_mma:
//   C[M,N] = A[M,K] @ B[N,K]^T   (bf16 inputs, f32 accumulate/output)
// Each 128-thread block computes a 64x64 output tile. Per 64-wide K-chunk the
// A[64,64] and B[64,64] strips are staged into shared memory with vectorized
// 16-byte loads (uint4; 8 consecutive-tid loads cover a full 128B line) and
// reused by all four warps: 4x global-traffic reduction, 4 k-steps of wmma per
// sync pair. Requires M,N,K % 16 == 0 (same contract as the original) and
// K % 64 == 0 for the vector loads (all call sites use K in {1536, 6144}).
// Edge 64-blocks in M/N are handled by skipping out-of-range 16x16 sub-tiles
// and zero-filling out-of-range staged rows.
// Param order matches matmul_transb_mma: (A, B, C, M, K, N).

#define KT 64
#define PADV 4                 // uint4 padding = 8 bf16 -> dodges bank conflicts

extern "C" __global__ void matmul_transb_mma_tiled(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    float* __restrict__ C,
    int M, int K, int N) {
  __shared__ uint4 As[64][KT / 8 + PADV];   // 64 rows x 64 bf16 (+pad)
  __shared__ uint4 Bs[64][KT / 8 + PADV];
  const int ldm = (KT / 8 + PADV) * 8;      // smem leading dim in bf16 elems

  const int block_m = blockIdx.y * 64;
  const int block_n = blockIdx.x * 64;
  const int warp = threadIdx.x >> 5;
  const int wm = (warp >> 1) * 32;
  const int wn = (warp & 1) * 32;

  fragment<accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j) fill_fragment(acc[i][j], 0.0f);

  const int tid = threadIdx.x;
  // stage layout: 8 uint4 per row; tids 0..7 -> row 0, 8..15 -> row 1, ...
  const int lr = tid >> 3;                  // 0..15: base row (steps by 16)
  const int lc = tid & 7;                   // 0..7: uint4 column
  const uint4 zero4 = make_uint4(0, 0, 0, 0);

  for (int k0 = 0; k0 < K; k0 += KT) {
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {        // 4 x 16 rows = 64
      int r = lr + rr * 16;
      int am = block_m + r, bn = block_n + r;
      As[r][lc] = (am < M) ? *(const uint4*)(A + (long)am * K + k0 + lc * 8) : zero4;
      Bs[r][lc] = (bn < N) ? *(const uint4*)(B + (long)bn * K + k0 + lc * 8) : zero4;
    }
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < KT; kk += 16) {
      fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major> a[2];
      fragment<matrix_b, 16, 16, 16, __nv_bfloat16, col_major> b[2];
#pragma unroll
      for (int i = 0; i < 2; ++i)
        load_matrix_sync(a[i], (const __nv_bfloat16*)&As[wm + i * 16][0] + kk, ldm);
#pragma unroll
      for (int j = 0; j < 2; ++j)
        load_matrix_sync(b[j], (const __nv_bfloat16*)&Bs[wn + j * 16][0] + kk, ldm);
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int cm = block_m + wm + i * 16, cn = block_n + wn + j * 16;
      if (cm < M && cn < N)
        store_matrix_sync(C + (long)cm * N + cn, acc[i][j], N, mem_row_major);
    }
}

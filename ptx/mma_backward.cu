#include <mma.h>
#include <cuda_bf16.h>
using namespace nvcuda::wmma;
// forward: C[M,N] = A[M,K] @ B[N,K]^T
// backward_a: dA[M,K] = dC[M,N] @ B[N,K]   (contract over N; standard layout)
extern "C" __global__ void matmul_transb_mma_backward_a(
    const __nv_bfloat16* dC, const __nv_bfloat16* B, float* dA,
    int M, int N, int K) {
  int tm = blockIdx.y * 16, tk = blockIdx.x * 16;
  fragment<accumulator,16,16,16,float> acc; fill_fragment(acc, 0.0f);
  for (int n0 = 0; n0 < N; n0 += 16) {
    fragment<matrix_a,16,16,16,__nv_bfloat16,row_major> a; // dC[M,N] tile, ldm=N
    fragment<matrix_b,16,16,16,__nv_bfloat16,row_major> b; // B[N,K] tile, ldm=K
    load_matrix_sync(a, dC + tm*N + n0, N);
    load_matrix_sync(b, B  + n0*K + tk, K);
    mma_sync(acc, a, b, acc);
  }
  store_matrix_sync(dA + tm*K + tk, acc, K, mem_row_major);
}
// backward_b: dB[N,K] = dC^T[N,M] @ A[M,K]  (contract over M; dC transposed)
extern "C" __global__ void matmul_transb_mma_backward_b(
    const __nv_bfloat16* A, const __nv_bfloat16* dC, float* dB,
    int M, int N, int K) {
  int tn = blockIdx.y * 16, tk = blockIdx.x * 16;
  fragment<accumulator,16,16,16,float> acc; fill_fragment(acc, 0.0f);
  for (int m0 = 0; m0 < M; m0 += 16) {
    fragment<matrix_a,16,16,16,__nv_bfloat16,col_major> a; // dC[M,N] read col-major => dC^T tile, ldm=N
    fragment<matrix_b,16,16,16,__nv_bfloat16,row_major> b; // A[M,K] tile, ldm=K
    load_matrix_sync(a, dC + m0*N + tn, N);
    load_matrix_sync(b, A  + m0*K + tk, K);
    mma_sync(acc, a, b, acc);
  }
  store_matrix_sync(dB + tn*K + tk, acc, K, mem_row_major);
}

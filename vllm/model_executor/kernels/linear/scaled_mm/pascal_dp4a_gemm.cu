// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// R27 experimental CUDA dp4a W8A8 GEMM (sm_61). C[M,N] = ((A_q W_q^T) * sa) *
// sw -> fp16
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#define BM 128
#define BN 128
#define BKW 16  // int32 words per k-step (64 int8)
#define LD 132  // smem leading dim (words), multiple of 4
#define NT 256

__global__ void __launch_bounds__(NT, 2)
    gemm_prefill(const int* __restrict__ A, const int* __restrict__ W,
                 half* __restrict__ C, const float* __restrict__ sa,
                 const float* __restrict__ sw, int M, int N, int KW) {
  __shared__ __align__(16) int sA[2][BKW][LD];
  __shared__ __align__(16) int sB[2][BKW][LD];
  const int t = threadIdx.x;
  const int tx = t & 15, ty = t >> 4;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;

  // global->smem mapping: 512 int4 chunks per tile, 2 per thread
  int rowA[2], rowB[2], kc[2];
  const int4* gA[2];
  const int4* gB[2];
#pragma unroll
  for (int i = 0; i < 2; i++) {
    int c = t + NT * i;
    int r = c >> 2;
    kc[i] = c & 3;
    rowA[i] = r;
    rowB[i] = r;
    int ra = min(m0 + r, M - 1), rb = min(n0 + r, N - 1);
    gA[i] = reinterpret_cast<const int4*>(A + (size_t)ra * KW) + kc[i];
    gB[i] = reinterpret_cast<const int4*>(W + (size_t)rb * KW) + kc[i];
  }
  int acc[8][8];
#pragma unroll
  for (int i = 0; i < 8; i++)
#pragma unroll
    for (int j = 0; j < 8; j++) acc[i][j] = 0;

  const int nsteps = KW / BKW;
  int4 pa[2], pb[2];
#pragma unroll
  for (int i = 0; i < 2; i++) {
    pa[i] = __ldg(gA[i]);
    pb[i] = __ldg(gB[i]);
  }
#pragma unroll
  for (int i = 0; i < 2; i++) {
    int* da = &sA[0][kc[i] * 4][rowA[i]];
    int* db = &sB[0][kc[i] * 4][rowB[i]];
    da[0] = pa[i].x;
    da[LD] = pa[i].y;
    da[2 * LD] = pa[i].z;
    da[3 * LD] = pa[i].w;
    db[0] = pb[i].x;
    db[LD] = pb[i].y;
    db[2 * LD] = pb[i].z;
    db[3 * LD] = pb[i].w;
  }
  __syncthreads();
  for (int s = 0; s < nsteps; s++) {
    const int cur = s & 1, nxt = cur ^ 1;
    if (s + 1 < nsteps) {
#pragma unroll
      for (int i = 0; i < 2; i++) {
        pa[i] = __ldg(gA[i] + (s + 1) * 4);
        pb[i] = __ldg(gB[i] + (s + 1) * 4);
      }
    }
#pragma unroll
    for (int k = 0; k < BKW; k++) {
      int4 a0 = *reinterpret_cast<const int4*>(&sA[cur][k][ty * 4]);
      int4 a1 = *reinterpret_cast<const int4*>(&sA[cur][k][64 + ty * 4]);
      int4 b0 = *reinterpret_cast<const int4*>(&sB[cur][k][tx * 4]);
      int4 b1 = *reinterpret_cast<const int4*>(&sB[cur][k][64 + tx * 4]);
      int av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      int bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
      for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = __dp4a(av[i], bv[j], acc[i][j]);
    }
    if (s + 1 < nsteps) {
#pragma unroll
      for (int i = 0; i < 2; i++) {
        int* da = &sA[nxt][kc[i] * 4][rowA[i]];
        int* db = &sB[nxt][kc[i] * 4][rowB[i]];
        da[0] = pa[i].x;
        da[LD] = pa[i].y;
        da[2 * LD] = pa[i].z;
        da[3 * LD] = pa[i].w;
        db[0] = pb[i].x;
        db[LD] = pb[i].y;
        db[2 * LD] = pb[i].z;
        db[3 * LD] = pb[i].w;
      }
    }
    __syncthreads();
  }
  // epilogue: (acc*sa)*sw -> half
#pragma unroll
  for (int i = 0; i < 8; i++) {
    int m = m0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + (i - 4));
    if (m >= M) continue;
    float s_a = sa[m];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      int n = n0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + (j - 4));
      if (n >= N) continue;
      C[(size_t)m * N + n] = __float2half((float(acc[i][j]) * s_a) * sw[n]);
    }
  }
}

// Decode GEMV: warp handles NG output columns for MT rows. lane strides K by
// 16B. RS > 1 (D4-3 L1, M = 17..32): RS consecutive warps of a block cover the
// same NG columns for row slices [s*MT, s*MT+MT), so their identical weight
// loads are issued together and the repeats are served by L2 instead of DRAM;
// per-thread accumulators stay at MT x NG (no 255-register cap at 32 rows).
template <int MT, int NG, int U, int RS = 1>
__global__ void __launch_bounds__(128)
    gemm_small_m(const int4* __restrict__ A, const int4* __restrict__ W,
                 half* __restrict__ C, const float* __restrict__ sa,
                 const float* __restrict__ sw, int M, int N,
                 int KV /* K in int4 units */) {
  const int gwarp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
  const int warp = gwarp / RS;
  const int m0 = (gwarp % RS) * MT;
  const int lane = threadIdx.x & 31;
  const int n0 = warp * NG;
  if (n0 >= N || (RS > 1 && m0 >= M))
    return;  // RS == 1: m0 == 0, test compiled out
  int acc[MT][NG];
#pragma unroll
  for (int m = 0; m < MT; m++)
#pragma unroll
    for (int g = 0; g < NG; g++) acc[m][g] = 0;
  const int4* wp[NG];
#pragma unroll
  for (int g = 0; g < NG; g++) wp[g] = W + (size_t)min(n0 + g, N - 1) * KV;
  for (int k = lane; k < KV; k += 32 * U) {
    int4 w[U][NG];
#pragma unroll
    for (int u = 0; u < U; u++)
#pragma unroll
      for (int g = 0; g < NG; g++) {
        int kk = k + 32 * u;
        w[u][g] = kk < KV ? __ldcs(wp[g] + kk) : make_int4(0, 0, 0, 0);
      }
#pragma unroll
    for (int u = 0; u < U; u++) {
      int kk = k + 32 * u;
#pragma unroll
      for (int m = 0; m < MT; m++) {
        int4 x = kk < KV ? __ldg(A + (size_t)min(m0 + m, M - 1) * KV + kk)
                         : make_int4(0, 0, 0, 0);
#pragma unroll
        for (int g = 0; g < NG; g++) {
          acc[m][g] = __dp4a(x.x, w[u][g].x, acc[m][g]);
          acc[m][g] = __dp4a(x.y, w[u][g].y, acc[m][g]);
          acc[m][g] = __dp4a(x.z, w[u][g].z, acc[m][g]);
          acc[m][g] = __dp4a(x.w, w[u][g].w, acc[m][g]);
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MT; m++)
#pragma unroll
    for (int g = 0; g < NG; g++) {
      int v = acc[m][g];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
      acc[m][g] = v;
    }
  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < MT; m++) {
      if (m0 + m >= M) break;
#pragma unroll
      for (int g = 0; g < NG; g++) {
        int n = n0 + g;
        if (n < N)
          C[(size_t)(m0 + m) * N + n] =
              __float2half((float(acc[m][g]) * sa[m0 + m]) * sw[n]);
      }
    }
  }
}

template <int MT, int NG, int U = 4, int RS = 1>
static void launch_small(const torch::Tensor& x, const torch::Tensor& w,
                         torch::Tensor& out, const torch::Tensor& sa,
                         const torch::Tensor& sw, int M, int N, int K) {
  int warps_per_block = 4;
  int nwarps = ((N + NG - 1) / NG) * RS;
  int blocks = (nwarps + warps_per_block - 1) / warps_per_block;
  gemm_small_m<MT, NG, U, RS>
      <<<blocks, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
          (const int4*)x.data_ptr<int8_t>(), (const int4*)w.data_ptr<int8_t>(),
          (half*)out.data_ptr<at::Half>(), sa.data_ptr<float>(),
          sw.data_ptr<float>(), M, N, K / 16);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor dp4a_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor sa,
                        torch::Tensor sw) {
  int M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(K % 64 == 0 && x.is_contiguous() && w.is_contiguous());
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && sa.is_cuda() && sw.is_cuda());
  TORCH_CHECK(x.device() == w.device() && x.device() == sa.device() &&
              x.device() == sw.device());
  TORCH_CHECK(x.scalar_type() == torch::kInt8 &&
              w.scalar_type() == torch::kInt8);
  TORCH_CHECK(sa.scalar_type() == torch::kFloat32 &&
              sw.scalar_type() == torch::kFloat32);
  TORCH_CHECK(sa.numel() == M && sw.numel() == N && sa.is_contiguous() &&
              sw.is_contiguous());
  TORCH_CHECK(w.size(1) == K && M > 0 && N > 0);
  const c10::cuda::CUDAGuard device_guard(x.device());
  auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat16));
  if (M <= 16) {
    // R28: M=5-16 re-blocked (more columns per warp, no K unroll): 1.1-1.3x the
    // M=1 time instead of 1.8-2.9x; identical integer sums (see
    // r27f_cuda_gemm_gate.py).
    if (M <= 1)
      launch_small<1, 2>(x, w, out, sa, sw, M, N, K);
    else if (M <= 2)
      launch_small<2, 2>(x, w, out, sa, sw, M, N, K);
    else if (M <= 4)
      launch_small<4, 2>(x, w, out, sa, sw, M, N, K);
    else if (M <= 8)
      launch_small<8, 8, 1>(x, w, out, sa, sw, M, N, K);
    else if (M <= 12)
      launch_small<12, 8, 1>(x, w, out, sa, sw, M, N, K);
    else
      launch_small<16, 4, 1>(x, w, out, sa, sw, M, N, K);
  } else if (M <= 32) {
    // D4-3 L1: speculative verify batches (rows = seqs x (1 + k)). Weighted
    // time vs M=1 on the dense production shapes: 1.6x (M=17-24) / 1.9-2.0x
    // (M=25-32) instead of 2.9x with the prefill tile; identical integer sums
    // (lever study, gate K1).
    if (M <= 24)
      launch_small<24, 4, 1>(x, w, out, sa, sw, M, N, K);
    else
      launch_small<16, 4, 1, 2>(x, w, out, sa, sw, M, N, K);
  } else {
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    gemm_prefill<<<grid, NT, 0, c10::cuda::getCurrentCUDAStream()>>>(
        (const int*)x.data_ptr<int8_t>(), (const int*)w.data_ptr<int8_t>(),
        (half*)out.data_ptr<at::Half>(), sa.data_ptr<float>(),
        sw.data_ptr<float>(), M, N, K / 4);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}
// Experiment entry: force a (MT, NG) GEMV tiling for M <= MT (R28 sweep).
torch::Tensor dp4a_gemm_cfg(torch::Tensor x, torch::Tensor w, torch::Tensor sa,
                            torch::Tensor sw, int64_t mt, int64_t ng,
                            int64_t u) {
  int M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(K % 64 == 0 && x.is_contiguous() && w.is_contiguous() &&
              (mt == 0 || M <= mt));
  const c10::cuda::CUDAGuard device_guard(x.device());
  auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat16));
  if (mt == 0) {  // D4-3 L1 baseline: the prefill tile at any M (what M
                  // = 17..32 used before)
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    gemm_prefill<<<grid, NT, 0, c10::cuda::getCurrentCUDAStream()>>>(
        (const int*)x.data_ptr<int8_t>(), (const int*)w.data_ptr<int8_t>(),
        (half*)out.data_ptr<at::Half>(), sa.data_ptr<float>(),
        sw.data_ptr<float>(), M, N, K / 4);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
  }
#define CFG(MT_, NG_, U_)                                   \
  if (mt == MT_ && ng == NG_ && u == U_) {                  \
    launch_small<MT_, NG_, U_>(x, w, out, sa, sw, M, N, K); \
    return out;                                             \
  }
  // D4-3 L1 row-sliced variants: u encodes 10 * RS + U (e.g. 21 = RS 2, U 1); M
  // <= MT * RS.
#define CFGRS(MT_, NG_, U_, RS_)                                 \
  if (mt == MT_ * RS_ && ng == NG_ && u == 10 * RS_ + U_) {      \
    launch_small<MT_, NG_, U_, RS_>(x, w, out, sa, sw, M, N, K); \
    return out;                                                  \
  }
  CFGRS(16, 4, 1, 2)
  CFGRS(16, 8, 1, 2)
  CFGRS(12, 8, 1, 2)
  CFGRS(8, 8, 1, 4)
  CFGRS(16, 2, 1, 2)
#undef CFGRS
  // clang-format off
  CFG(8, 4, 4)
  CFG(8, 4, 2)
  CFG(8, 4, 1)
  CFG(8, 8, 2)
  CFG(8, 8, 1)
  CFG(12, 4, 4)
  CFG(12, 4, 2)
  CFG(12, 4, 1)
  CFG(12, 8, 2)
  CFG(12, 8, 1)
  CFG(16, 4, 4)
  CFG(16, 4, 2)
  CFG(16, 4, 1)
  CFG(16, 8, 2)
  CFG(16, 8, 1)
  // D4-3 L1 sweep: M = 17..32 (speculative verify batches).
  CFG(20, 4, 1)
  CFG(24, 2, 1)
  CFG(24, 4, 1)
  CFG(24, 8, 1)
  CFG(32, 2, 1)
  CFG(32, 4, 1)
  CFG(32, 4, 2)
  CFG(32, 8, 1)
  // clang-format on
#undef CFG
  TORCH_CHECK(false, "unsupported (MT, NG)");
  return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("dp4a_gemm", &dp4a_gemm);
  m.def("dp4a_gemm_cfg", &dp4a_gemm_cfg);
}

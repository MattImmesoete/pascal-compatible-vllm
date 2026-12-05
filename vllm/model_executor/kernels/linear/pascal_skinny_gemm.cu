// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// Pascal (sm_61) skinny fp16 GEMM for unquantized linears at small M (D4-3 L2;
// the sm_61 counterpart of ROCm's wvSplitK skinny path in
// dispatch_unquantized_gemm), y[M,N] = x[M,K] @ W[N,K]^T (+ bias), 2 <= M
// <= 16. A warp owns NG output columns for all MT rows; lanes stride K by 16 B
// (8 halves). Weights are read once (streaming loads), activations through the
// read-only cache. Products and sums in fp32 (P40 fp16 arithmetic runs at 1/64
// rate), one fp16 rounding at the end. Bias is added in fp32 before that
// rounding.
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

__device__ __forceinline__ void h8_to_f8(const int4 v, float* f) {
  const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 t = __half22float2(h[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
  }
}

template <int MT, int NG>
__global__ void __launch_bounds__(128)
    skinny_gemm_f16(const int4* __restrict__ X, const int4* __restrict__ W,
                    const half* __restrict__ bias, half* __restrict__ Y, int M,
                    int N, int KV /* K in int4 (8-half) units */) {
  const int warp = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int n0 = warp * NG;
  if (n0 >= N) return;
  float acc[MT][NG];
#pragma unroll
  for (int m = 0; m < MT; m++)
#pragma unroll
    for (int g = 0; g < NG; g++) acc[m][g] = 0.f;
  const int4* wp[NG];
#pragma unroll
  for (int g = 0; g < NG; g++) wp[g] = W + (size_t)min(n0 + g, N - 1) * KV;
  for (int k = lane; k < KV; k += 32) {
    float wf[NG][8];
#pragma unroll
    for (int g = 0; g < NG; g++) h8_to_f8(__ldcs(wp[g] + k), wf[g]);
#pragma unroll
    for (int m = 0; m < MT; m++) {
      float xf[8];
      h8_to_f8(__ldg(X + (size_t)min(m, M - 1) * KV + k), xf);
#pragma unroll
      for (int g = 0; g < NG; g++)
#pragma unroll
        for (int i = 0; i < 8; i++)
          acc[m][g] = fmaf(xf[i], wf[g][i], acc[m][g]);
    }
  }
#pragma unroll
  for (int m = 0; m < MT; m++)
#pragma unroll
    for (int g = 0; g < NG; g++) {
      float v = acc[m][g];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
      acc[m][g] = v;
    }
  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < MT; m++) {
      if (m >= M) break;
#pragma unroll
      for (int g = 0; g < NG; g++) {
        int n = n0 + g;
        if (n < N) {
          float v = acc[m][g];
          if (bias != nullptr) v += __half2float(bias[n]);
          Y[(size_t)m * N + n] = __float2half_rn(v);
        }
      }
    }
  }
}

template <int MT, int NG>
static void launch(const torch::Tensor& x, const torch::Tensor& w,
                   const c10::optional<torch::Tensor>& b, torch::Tensor& y,
                   int M, int N, int K) {
  const int warps_per_block = 4;
  const int nwarps = (N + NG - 1) / NG;
  const int blocks = (nwarps + warps_per_block - 1) / warps_per_block;
  skinny_gemm_f16<MT, NG>
      <<<blocks, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
          (const int4*)x.data_ptr<at::Half>(),
          (const int4*)w.data_ptr<at::Half>(),
          b.has_value() ? (const half*)b->data_ptr<at::Half>() : nullptr,
          (half*)y.data_ptr<at::Half>(), M, N, K / 8);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static void check_inputs(const torch::Tensor& x, const torch::Tensor& w,
                         const c10::optional<torch::Tensor>& b) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.dim() == 2 && w.dim() == 2);
  TORCH_CHECK(x.scalar_type() == torch::kHalf &&
              w.scalar_type() == torch::kHalf);
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() &&
              x.size(1) == w.size(1) && x.size(1) % 8 == 0);
  TORCH_CHECK(x.size(0) >= 1 && x.size(0) <= 16);
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) % 16) == 0 &&
              (reinterpret_cast<uintptr_t>(w.data_ptr()) % 16) == 0);
  if (b.has_value())
    TORCH_CHECK(b->is_cuda() && b->scalar_type() == torch::kHalf &&
                b->is_contiguous() && b->numel() == w.size(0));
}

// Production entry (tilings from the D4-3 L2 sweep on a P40: 0.23x cuBLAS for M
// = 2..8, 0.29x for M = 9..16).
torch::Tensor skinny_gemm(torch::Tensor x, torch::Tensor w,
                          c10::optional<torch::Tensor> b) {
  check_inputs(x, w, b);
  const int M = x.size(0), K = x.size(1), N = w.size(0);
  const c10::cuda::CUDAGuard guard(x.device());
  auto y = torch::empty({M, N}, x.options());
  if (M <= 4)
    launch<4, 4>(x, w, b, y, M, N, K);
  else if (M <= 8)
    launch<8, 4>(x, w, b, y, M, N, K);
  else
    launch<16, 2>(x, w, b, y, M, N, K);
  return y;
}

// Experiment entry: force a tiling (mt, ng) for M <= mt.
torch::Tensor skinny_gemm_cfg(torch::Tensor x, torch::Tensor w,
                              c10::optional<torch::Tensor> b, int64_t mt,
                              int64_t ng) {
  check_inputs(x, w, b);
  const int M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(M <= mt);
  const c10::cuda::CUDAGuard guard(x.device());
  auto y = torch::empty({M, N}, x.options());
#define CFG(MT_, NG_)                      \
  if (mt == MT_ && ng == NG_) {            \
    launch<MT_, NG_>(x, w, b, y, M, N, K); \
    return y;                              \
  }
  CFG(4, 4)
  CFG(8, 4)
  CFG(8, 8)
  CFG(16, 2)
  CFG(16, 4)
#undef CFG
  TORCH_CHECK(false, "unsupported (mt, ng)");
  return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("skinny_gemm", &skinny_gemm);
  m.def("skinny_gemm_cfg", &skinny_gemm_cfg);
}

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// Dense linear layers kept quantized (D3-3): y[M, N] = x[M, K] . W^T with W =
// codes * scale.
//
// W is stored repacked from the GGUF blocks, exactly: int8 codes [N, K]
// (row-major) and one scale per G consecutive values of a row, scales [N, K /
// G]. Q8_0 -> G = 32, fp16 scale (the block's d); Q6_K -> G = 16, fp32 scale (d
// * sub-block scale, exact in fp32). Activations and outputs are fp16; products
// and sums are fp32.
//
// dq_small_kernel (decode, small M): each warp owns R output rows and keeps MT
// tokens' accumulators in registers, so a weight byte is read from DRAM once
// per MT tokens and each activation vector is read once per R rows. A lane
// handles 8 consecutive values of K per 256-wide step (one int2 of codes); KS
// warps of a block may split K for the same rows (reduced through shared memory
// in a fixed order). No atomics: results are deterministic.
//
// dq_dequant_kernel: fp16 copy of rows of W, bit-identical to the loader's fp32
// decode + one rounding to fp16 (quants.dequantize), so large-M calls can use
// F.linear with exactly the weight the unquantized path used.
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

namespace {

__device__ __forceinline__ float ld_scale(const __half* p) {
  return __half2float(*p);
}
__device__ __forceinline__ float ld_scale(const float* p) { return *p; }

__device__ __forceinline__ void unpack8_i8(int2 v, float* w) {
  w[0] = (float)(int8_t)(v.x);
  w[1] = (float)(int8_t)(v.x >> 8);
  w[2] = (float)(int8_t)(v.x >> 16);
  w[3] = (float)(int8_t)(v.x >> 24);
  w[4] = (float)(int8_t)(v.y);
  w[5] = (float)(int8_t)(v.y >> 8);
  w[6] = (float)(int8_t)(v.y >> 16);
  w[7] = (float)(int8_t)(v.y >> 24);
}

__device__ __forceinline__ void unpack8_h(uint4 v, float* f) {
  const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float2 t = __half22float2(h[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
  }
}

template <int G, typename ST, int MT, int R, int KS>
__global__ void __launch_bounds__(128)
    dq_small_kernel(const int8_t* __restrict__ codes,
                    const ST* __restrict__ scales, const __half* __restrict__ x,
                    __half* __restrict__ y, int M, int N, int K, int ldx,
                    int ldy) {
  constexpr int WR = 4 / KS;  // row groups per block
  __shared__ float red[KS > 1 ? WR * KS * R * MT : 1];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rg = warp / KS, ks = warp % KS;
  const int row0 = (blockIdx.x * WR + rg) * R;
  const int steps = (K + 255) / 256;
  const int kg = K / G;
  for (int m0 = 0; m0 < M; m0 += MT) {
    const int nt = min(MT, M - m0);
    float acc[R][MT];
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
      for (int m = 0; m < MT; m++) acc[r][m] = 0.f;
    for (int s = ks; s < steps; s += KS) {
      const int k = s * 256 + lane * 8;
      if (k < K) {
        int2 wv[R];
        float sc[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
          const int row = row0 + r;
          if (row < N) {
            wv[r] =
                *reinterpret_cast<const int2*>(codes + (long long)row * K + k);
            sc[r] = ld_scale(scales + (long long)row * kg + k / G);
          } else {
            wv[r] = make_int2(0, 0);
            sc[r] = 0.f;
          }
        }
        float xf[MT][8];
#pragma unroll
        for (int m = 0; m < MT; m++) {
          if (m < nt)
            unpack8_h(*reinterpret_cast<const uint4*>(
                          x + (long long)(m0 + m) * ldx + k),
                      xf[m]);
          else {
#pragma unroll
            for (int i = 0; i < 8; i++) xf[m][i] = 0.f;
          }
        }
#pragma unroll
        for (int r = 0; r < R; r++) {
          float w[8];
          unpack8_i8(wv[r], w);
#pragma unroll
          for (int m = 0; m < MT; m++) {
            float d = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) d = fmaf(w[i], xf[m][i], d);
            acc[r][m] = fmaf(sc[r], d, acc[r][m]);
          }
        }
      }
    }
    // warp reduction (butterfly: every lane ends with the same total, fixed
    // order)
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
      for (int m = 0; m < MT; m++) {
        float v = acc[r][m];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
          v += __shfl_xor_sync(0xffffffffu, v, o);
        acc[r][m] = v;
      }
    if (KS == 1) {
#pragma unroll
      for (int r = 0; r < R; r++)
#pragma unroll
        for (int m = 0; m < MT; m++) {
          const int row = row0 + r;
          if (lane == ((r * MT + m) & 31) && row < N && m < nt)
            y[(long long)(m0 + m) * ldy + row] = __float2half_rn(acc[r][m]);
        }
    } else {
#pragma unroll
      for (int r = 0; r < R; r++)
#pragma unroll
        for (int m = 0; m < MT; m++)
          if (lane == ((r * MT + m) & 31))
            red[((rg * KS + ks) * R + r) * MT + m] = acc[r][m];
      __syncthreads();
      if (ks == 0) {
        for (int idx = lane; idx < R * MT; idx += 32) {
          const int r = idx / MT, m = idx % MT, row = row0 + r;
          float v = 0.f;
#pragma unroll
          for (int j = 0; j < KS; j++)
            v += red[((rg * KS + j) * R + r) * MT + m];
          if (row < N && m < nt)
            y[(long long)(m0 + m) * ldy + row] = __float2half_rn(v);
        }
      }
      __syncthreads();
    }
  }
}

template <int G, typename ST>
__global__ void dq_dequant_kernel(const int8_t* __restrict__ codes,
                                  const ST* __restrict__ scales,
                                  __half* __restrict__ out, long long row0,
                                  long long nrows, int K) {
  const long long n8 = nrows * (K / 8);
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n8;
       i += (long long)gridDim.x * blockDim.x) {
    const long long r = i / (K / 8), k = (i % (K / 8)) * 8;
    const long long row = row0 + r;
    const int2 v = *reinterpret_cast<const int2*>(codes + row * K + k);
    const float sc = ld_scale(scales + row * (K / G) + k / G);
    float w[8];
    unpack8_i8(v, w);
    __align__(16) __half h[8];
#pragma unroll
    for (int j = 0; j < 8; j++) h[j] = __float2half_rn(w[j] * sc);
    *reinterpret_cast<uint4*>(out + r * K + k) =
        *reinterpret_cast<const uint4*>(h);
  }
}

// out[t, :] = fp16(codes[ids[t]] * scales) (embedding rows; same single
// rounding as the loader's fp16 weight)
template <int G, typename ST>
__global__ void dq_embed_kernel(const int8_t* __restrict__ codes,
                                const ST* __restrict__ scales,
                                const int64_t* __restrict__ ids,
                                __half* __restrict__ out, long long n_tok,
                                int K, long long n_rows) {
  const long long n8 = n_tok * (K / 8);
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n8;
       i += (long long)gridDim.x * blockDim.x) {
    const long long t = i / (K / 8), k = (i % (K / 8)) * 8;
    const long long row = ids[t];
    __align__(16) __half h[8];
    if (row < 0 || row >= n_rows) {
#pragma unroll
      for (int j = 0; j < 8; j++)
        h[j] = __float2half_rn(
            __int_as_float(0x7fc00000));  // NaN: out-of-range id
    } else {
      const int2 v = *reinterpret_cast<const int2*>(codes + row * K + k);
      const float sc = ld_scale(scales + row * (K / G) + k / G);
      float w[8];
      unpack8_i8(v, w);
#pragma unroll
      for (int j = 0; j < 8; j++) h[j] = __float2half_rn(w[j] * sc);
    }
    *reinterpret_cast<uint4*>(out + t * K + k) =
        *reinterpret_cast<const uint4*>(h);
  }
}

void check_w(const at::Tensor& codes, const at::Tensor& scales, int64_t g) {
  TORCH_CHECK(codes.is_cuda() && codes.scalar_type() == at::kChar &&
                  codes.dim() == 2 && codes.is_contiguous(),
              "codes: int8 [N, K] contiguous CUDA");
  TORCH_CHECK(g == 16 || g == 32, "group size must be 16 or 32");
  const int64_t n = codes.size(0), k = codes.size(1);
  TORCH_CHECK(k % 32 == 0, "K must be a multiple of 32");
  TORCH_CHECK(scales.is_cuda() && scales.is_contiguous() && scales.dim() == 2 &&
                  scales.size(0) == n && scales.size(1) == k / g,
              "scales: [N, K/G] contiguous CUDA");
  TORCH_CHECK((g == 32 && scales.scalar_type() == at::kHalf) ||
                  (g == 16 && scales.scalar_type() == at::kFloat),
              "G=32 needs fp16 scales, G=16 fp32 scales");
}

}  // namespace

// y[M, N] (fp16, row stride ldy = y.stride(0)) = x[M, K] (fp16, row stride
// x.stride(0)) . (codes * scales)^T
void dq_small(const at::Tensor& codes, const at::Tensor& scales, int64_t g,
              const at::Tensor& x, at::Tensor& y, int64_t mt, int64_t r,
              int64_t ks) {
  check_w(codes, scales, g);
  const int64_t n = codes.size(0), k = codes.size(1);
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 2 &&
                  x.size(1) == k && x.stride(1) == 1 && x.stride(0) % 8 == 0,
              "x: fp16 [M, K], unit inner stride, row stride % 8");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "x must be 16-byte aligned");
  TORCH_CHECK(y.is_cuda() && y.scalar_type() == at::kHalf && y.dim() == 2 &&
                  y.size(0) == x.size(0) && y.size(1) == n && y.stride(1) == 1,
              "y: fp16 [M, N], unit inner stride");
  const int64_t m = x.size(0);
  if (m == 0) return;
  const at::cuda::CUDAGuard guard(codes.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const int8_t* c = codes.data_ptr<int8_t>();
  const __half* xp = reinterpret_cast<const __half*>(x.data_ptr());
  __half* yp = reinterpret_cast<__half*>(y.data_ptr());
  const int M = (int)m, N = (int)n, K = (int)k, ldx = (int)x.stride(0),
            ldy = (int)y.stride(0);
  bool launched = false;
#define DQ_RUN(G_, ST_, MT_, R_, KS_)                                        \
  if (!launched && g == G_ && mt == MT_ && r == R_ && ks == KS_) {           \
    const int rows_per_block = (4 / KS_) * R_;                               \
    dq_small_kernel<G_, ST_, MT_, R_, KS_>                                   \
        <<<(unsigned)((N + rows_per_block - 1) / rows_per_block), 128, 0,    \
           st>>>(c, reinterpret_cast<const ST_*>(scales.data_ptr()), xp, yp, \
                 M, N, K, ldx, ldy);                                         \
    launched = true;                                                         \
  }
#define DQ_KS(G_, ST_, MT_, R_) \
  DQ_RUN(G_, ST_, MT_, R_, 1)   \
  DQ_RUN(G_, ST_, MT_, R_, 2) DQ_RUN(G_, ST_, MT_, R_, 4)
#define DQ_R(G_, ST_, MT_) \
  DQ_KS(G_, ST_, MT_, 1)   \
  DQ_KS(G_, ST_, MT_, 2) DQ_KS(G_, ST_, MT_, 4) DQ_KS(G_, ST_, MT_, 8)
#define DQ_MT(G_, ST_) \
  DQ_R(G_, ST_, 1) DQ_R(G_, ST_, 2) DQ_R(G_, ST_, 4) DQ_R(G_, ST_, 8)
  DQ_MT(32, __half)
  DQ_MT(16, float)
  TORCH_CHECK(launched,
              "dq_small: unsupported config (mt in 1,2,4,8; r in 1,2,4,8; ks "
              "in 1,2,4)");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// out[nrows, K] (fp16, contiguous) = fp16(codes[row0 : row0 + nrows] * scales)
void dq_dequant(const at::Tensor& codes, const at::Tensor& scales, int64_t g,
                int64_t row0, int64_t nrows, at::Tensor& out) {
  check_w(codes, scales, g);
  const int64_t k = codes.size(1);
  TORCH_CHECK(row0 >= 0 && nrows >= 0 && row0 + nrows <= codes.size(0),
              "row range out of bounds");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kHalf &&
                  out.is_contiguous() && out.numel() >= nrows * k,
              "out: fp16 contiguous, >= nrows*K");
  if (nrows == 0) return;
  const at::cuda::CUDAGuard guard(codes.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const long long n8 = nrows * (k / 8);
  const unsigned blocks =
      (unsigned)std::min<long long>((n8 + 255) / 256, 65535LL * 8);
  if (g == 32)
    dq_dequant_kernel<32, __half><<<blocks, 256, 0, st>>>(
        codes.data_ptr<int8_t>(),
        reinterpret_cast<const __half*>(scales.data_ptr()),
        reinterpret_cast<__half*>(out.data_ptr()), row0, nrows, (int)k);
  else
    dq_dequant_kernel<16, float><<<blocks, 256, 0, st>>>(
        codes.data_ptr<int8_t>(), scales.data_ptr<float>(),
        reinterpret_cast<__half*>(out.data_ptr()), row0, nrows, (int)k);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// out[T, K] (fp16, contiguous) = fp16(codes[ids] * scales); ids int64 [T]
void dq_embed(const at::Tensor& codes, const at::Tensor& scales, int64_t g,
              const at::Tensor& ids, at::Tensor& out) {
  check_w(codes, scales, g);
  const int64_t k = codes.size(1);
  TORCH_CHECK(ids.is_cuda() && ids.scalar_type() == at::kLong &&
                  ids.is_contiguous() && ids.dim() == 1,
              "ids: int64 [T] contiguous CUDA");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kHalf &&
                  out.is_contiguous() && out.numel() == ids.numel() * k,
              "out: fp16 [T, K]");
  if (ids.numel() == 0) return;
  const at::cuda::CUDAGuard guard(codes.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const long long n8 = ids.numel() * (k / 8);
  const unsigned blocks =
      (unsigned)std::min<long long>((n8 + 255) / 256, 65535LL * 8);
  if (g == 32)
    dq_embed_kernel<32, __half><<<blocks, 256, 0, st>>>(
        codes.data_ptr<int8_t>(),
        reinterpret_cast<const __half*>(scales.data_ptr()),
        ids.data_ptr<int64_t>(), reinterpret_cast<__half*>(out.data_ptr()),
        ids.numel(), (int)k, codes.size(0));
  else
    dq_embed_kernel<16, float><<<blocks, 256, 0, st>>>(
        codes.data_ptr<int8_t>(), scales.data_ptr<float>(),
        ids.data_ptr<int64_t>(), reinterpret_cast<__half*>(out.data_ptr()),
        ids.numel(), (int)k, codes.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("dq_small", &dq_small);
  m.def("dq_dequant", &dq_dequant);
  m.def("dq_embed", &dq_embed);
}

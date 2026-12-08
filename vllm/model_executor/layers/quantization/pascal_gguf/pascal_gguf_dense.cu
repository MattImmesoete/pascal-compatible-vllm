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
//
// dq_dp4a_kernel (prefill, opt-in PASCAL_GGUF_DENSE_DP4A=1, sm_61, G = 32):
// activations are rounded per group of 32 to int8, q = round(x / s) with
// s = max|x| / 127 (llama.cpp's Q8_1), and the products with the weight codes
// run on DP4A: y = sum over groups of (s_x * s_w) * dp4a(q, code). Activations
// are NOT exact, so outputs differ from the paths above by that rounding. Each
// output is one chain over K in order (independent of the other tokens).
//
// dq_decode_kernel (decode batches, opt-in PASCAL_GGUF_DECODE_DP4A=1, sm_61,
// G = 16 or 32): the same int8 activations and DP4A arithmetic in a tile sized
// for few tokens. It runs inside CUDA graphs: the activation scratch is the
// caller's. Matrices with few rows can split K over several blocks
// (dq_reduce_kernel sums the parts in a fixed order); the split must depend on
// the shape only, so that a token's result does not depend on its batch.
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

__device__ __forceinline__ int dp4a_s8(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 610
  return __dp4a(a, b, c);
#else  // same result; the host only launches this on sm_61
  #pragma unroll
  for (int i = 0; i < 32; i += 8)
    c += (int)(int8_t)(a >> i) * (int)(int8_t)(b >> i);
  return c;
#endif
}

// one item = 32 consecutive activations of one token -> 8 int8 words + scale
__global__ void dq_quantize_x_kernel(const __half* __restrict__ x,
                                     uint4* __restrict__ xq,
                                     float* __restrict__ xs, long long n,
                                     int ng, long long ldx) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += (long long)gridDim.x * blockDim.x) {
    const uint4* p =
        reinterpret_cast<const uint4*>(x + (i / ng) * ldx + (i % ng) * 32);
    float v[32];
#pragma unroll
    for (int k = 0; k < 4; k++) unpack8_h(p[k], v + 8 * k);
    float amax = 0.f, bad = 0.f;
#pragma unroll
    for (int k = 0; k < 32; k++) {
      amax = fmaxf(amax, fabsf(v[k]));
      bad = fmaf(v[k], 0.f, bad);  // NaN if any value is Inf or NaN
    }
    const float inv = amax > 0.f ? 127.f / amax : 0.f;
    uint32_t w[8];
#pragma unroll
    for (int k = 0; k < 8; k++) {
      uint32_t word = 0;
#pragma unroll
      for (int b = 0; b < 4; b++)
        word |= (uint32_t)(__float2int_rn(v[4 * k + b] * inv) & 0xFF)
                << (8 * b);
      w[k] = word;
    }
    xq[2 * i] = make_uint4(w[0], w[1], w[2], w[3]);
    xq[2 * i + 1] = make_uint4(w[4], w[5], w[6], w[7]);
    xs[i] = amax / 127.f + bad;  // a non-finite group gives non-finite outputs
  }
}

// Tile of the DP4A GEMM (sweep on a P40): BM tokens x BN rows, KG groups of 32
// per shared-memory stage, TM x TN outputs per thread.
constexpr int DP_BM = 32, DP_BN = 128, DP_KG = 2, DP_TM = 4, DP_TN = 8;
// An int32 sum |s| <= 32 * 127 * 127 < 2^22 seeded with the bits of 1.5 * 2^23
// is that float plus s, exactly (no int-to-float conversion per output).
constexpr int DP_SBIAS = 0x4B400000;
constexpr float DP_SBIAS_F = 12582912.f;

__global__ void __launch_bounds__((DP_BM / DP_TM) * (DP_BN / DP_TN))
    dq_dp4a_kernel(const int8_t* __restrict__ codes,
                   const __half* __restrict__ scales,
                   const uint4* __restrict__ xq, const float* __restrict__ xs,
                   __half* __restrict__ y, int M, int N, int ng) {
  constexpr int BM = DP_BM, BN = DP_BN, KG = DP_KG, TM = DP_TM, TN = DP_TN;
  constexpr int NTM = BM / TM, NT = NTM * (BN / TN);
  // [group][word][row]: a thread reads 4 neighbouring rows per 128-bit load and
  // neighbouring lanes read neighbouring banks
  __shared__ __align__(16) uint32_t Ws[KG][8][BN];
  __shared__ __align__(16) uint32_t Xs[KG][8][BM];
  __shared__ float Wd[KG][BN];
  __shared__ float Xd[KG][BM];
  const int tid = threadIdx.x;
  const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
  const int tm = tid % NTM, tn = tid / NTM;
  float acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; i++)
#pragma unroll
    for (int j = 0; j < TN; j++) acc[i][j] = 0.f;

  // The next stage's items are loaded into registers before the current
  // stage's arithmetic, so the loads overlap it. Past-the-end items are zero.
  constexpr int WI = (KG * BN + NT - 1) / NT, XI = (KG * BM + NT - 1) / NT;
  uint4 wr[WI][2], xr[XI][2];
  float ws[WI], xsr[XI];
  auto fetch = [&](int g0) {
#pragma unroll
    for (int u = 0; u < WI; u++) {
      const int it = tid + u * NT, r = it % BN, k = it / BN;
      wr[u][0] = wr[u][1] = make_uint4(0, 0, 0, 0);
      ws[u] = 0.f;
      if (it < KG * BN && g0 + k < ng && n0 + r < N) {
        const long long at = (long long)(n0 + r) * ng + g0 + k;
        const uint4* p = reinterpret_cast<const uint4*>(codes + at * 32);
        wr[u][0] = __ldg(p);
        wr[u][1] = __ldg(p + 1);
        ws[u] = __half2float(scales[at]);
      }
    }
#pragma unroll
    for (int u = 0; u < XI; u++) {
      const int it = tid + u * NT, r = it % BM, k = it / BM;
      xr[u][0] = xr[u][1] = make_uint4(0, 0, 0, 0);
      xsr[u] = 0.f;
      if (it < KG * BM && g0 + k < ng && m0 + r < M) {
        const long long at = (long long)(m0 + r) * ng + g0 + k;
        xr[u][0] = __ldg(xq + 2 * at);
        xr[u][1] = __ldg(xq + 2 * at + 1);
        xsr[u] = xs[at];
      }
    }
  };
  auto put = [](uint32_t* dst, int stride, const uint4* v) {
    dst[0] = v[0].x;
    dst[stride] = v[0].y;
    dst[2 * stride] = v[0].z;
    dst[3 * stride] = v[0].w;
    dst[4 * stride] = v[1].x;
    dst[5 * stride] = v[1].y;
    dst[6 * stride] = v[1].z;
    dst[7 * stride] = v[1].w;
  };
  fetch(0);
  for (int g0 = 0; g0 < ng; g0 += KG) {
    __syncthreads();
#pragma unroll
    for (int u = 0; u < WI; u++) {
      const int it = tid + u * NT, r = it % BN, k = it / BN;
      if (it >= KG * BN) continue;
      put(&Ws[k][0][r], BN, wr[u]);
      Wd[k][r] = ws[u];
    }
#pragma unroll
    for (int u = 0; u < XI; u++) {
      const int it = tid + u * NT, r = it % BM, k = it / BM;
      if (it >= KG * BM) continue;
      put(&Xs[k][0][r], BM, xr[u]);
      Xd[k][r] = xsr[u];
    }
    __syncthreads();
    if (g0 + KG < ng) fetch(g0 + KG);
#pragma unroll
    for (int k = 0; k < KG; k++) {
      int s[TM][TN];
#pragma unroll
      for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < TN; j++) s[i][j] = DP_SBIAS;
#pragma unroll
      for (int w = 0; w < 8; w++) {
        int a[TM], b[TN];
#pragma unroll
        for (int i = 0; i < TM; i += 4)
          *reinterpret_cast<int4*>(a + i) =
              *reinterpret_cast<const int4*>(&Xs[k][w][tm * TM + i]);
#pragma unroll
        for (int j = 0; j < TN; j += 4)
          *reinterpret_cast<int4*>(b + j) =
              *reinterpret_cast<const int4*>(&Ws[k][w][tn * TN + j]);
#pragma unroll
        for (int i = 0; i < TM; i++)
#pragma unroll
          for (int j = 0; j < TN; j++) s[i][j] = dp4a_s8(a[i], b[j], s[i][j]);
      }
      float xd[TM], wd[TN];
#pragma unroll
      for (int i = 0; i < TM; i++) xd[i] = Xd[k][tm * TM + i];
#pragma unroll
      for (int j = 0; j < TN; j++) wd[j] = Wd[k][tn * TN + j];
#pragma unroll
      for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < TN; j++)
          acc[i][j] = fmaf(__int_as_float(s[i][j]) - DP_SBIAS_F, xd[i] * wd[j],
                           acc[i][j]);
    }
  }
#pragma unroll
  for (int i = 0; i < TM; i++) {
    const int m = m0 + tm * TM + i;
    if (m >= M) continue;
#pragma unroll
    for (int j = 0; j < TN; j++) {
      const int n = n0 + tn * TN + j;
      if (n < N) y[(long long)m * N + n] = __float2half_rn(acc[i][j]);
    }
  }
}

__device__ __forceinline__ void put8(uint32_t* dst, int stride,
                                     const uint4* v) {
  dst[0] = v[0].x;
  dst[stride] = v[0].y;
  dst[2 * stride] = v[0].z;
  dst[3 * stride] = v[0].w;
  dst[4 * stride] = v[1].x;
  dst[5 * stride] = v[1].y;
  dst[6 * stride] = v[1].z;
  dst[7 * stride] = v[1].w;
}

// Scales of one (row, group of 32 values): one fp16 (G = 32) or two fp32 (16).
template <int NS>
struct DqScale;
template <>
struct DqScale<1> {
  typedef __half T;
  static __device__ __forceinline__ void load(const __half* p, float* o) {
    o[0] = __half2float(__ldg(p));
  }
};
template <>
struct DqScale<2> {
  typedef float T;
  static __device__ __forceinline__ void load(const float* p, float* o) {
    const float2 v = __ldg(reinterpret_cast<const float2*>(p));
    o[0] = v.x;
    o[1] = v.y;
  }
};

// Tile: BM tokens x DEC_BN rows per block, DEC_TM x DEC_TN outputs per thread,
// KG groups of 32 values of K per shared-memory stage. part == nullptr writes
// y; else block z of gridDim.z writes the partial sums of its share of K.
constexpr int DEC_BN = 64, DEC_TM = 4, DEC_TN = 4;

template <int NS, int BM, int KG>
__global__ void __launch_bounds__((BM / DEC_TM) * (DEC_BN / DEC_TN))
    dq_decode_kernel(const int8_t* __restrict__ codes,
                     const typename DqScale<NS>::T* __restrict__ scales,
                     const uint4* __restrict__ xq, const float* __restrict__ xs,
                     __half* __restrict__ y, float* __restrict__ part, int M,
                     int N, int ng) {
  constexpr int BN = DEC_BN, TM = DEC_TM, TN = DEC_TN;
  constexpr int NTM = BM / TM, NT = NTM * (BN / TN);
  // [group][word][row]: neighbouring lanes read neighbouring banks
  __shared__ __align__(16) uint32_t Ws[KG * 8 * BN];
  __shared__ __align__(16) uint32_t Xs[KG * 8 * BM];
  __shared__ float Wd[KG][NS][BN];
  __shared__ float Xd[KG][BM];
  const int tid = threadIdx.x;
  const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
  const int gbeg = (int)((long long)ng * blockIdx.z / gridDim.z);
  const int gend = (int)((long long)ng * (blockIdx.z + 1) / gridDim.z);
  const int tm = tid % NTM, tn = tid / NTM;
  float acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; i++)
#pragma unroll
    for (int j = 0; j < TN; j++) acc[i][j] = 0.f;

  // The next stage is loaded into registers before this stage's arithmetic, so
  // the loads overlap it. Past-the-end items are zero.
  constexpr int WI = (KG * BN + NT - 1) / NT, XI = (KG * BM + NT - 1) / NT;
  uint4 wr[WI][2], xr[XI][2];
  float ws[WI][NS], xsr[XI];
  auto fetch = [&](int g0) {
#pragma unroll
    for (int u = 0; u < WI; u++) {
      const int it = tid + u * NT, r = it % BN, k = it / BN;
      wr[u][0] = wr[u][1] = make_uint4(0, 0, 0, 0);
#pragma unroll
      for (int h = 0; h < NS; h++) ws[u][h] = 0.f;
      if (it < KG * BN && g0 + k < gend && n0 + r < N) {
        const long long at = (long long)(n0 + r) * ng + g0 + k;
        const uint4* p = reinterpret_cast<const uint4*>(codes + at * 32);
        wr[u][0] = __ldg(p);
        wr[u][1] = __ldg(p + 1);
        DqScale<NS>::load(scales + at * NS, ws[u]);
      }
    }
#pragma unroll
    for (int u = 0; u < XI; u++) {
      const int it = tid + u * NT, r = it % BM, k = it / BM;
      xr[u][0] = xr[u][1] = make_uint4(0, 0, 0, 0);
      xsr[u] = 0.f;
      if (it < KG * BM && g0 + k < gend && m0 + r < M) {
        const long long at = (long long)(m0 + r) * ng + g0 + k;
        xr[u][0] = __ldg(xq + 2 * at);
        xr[u][1] = __ldg(xq + 2 * at + 1);
        xsr[u] = xs[at];
      }
    }
  };
  fetch(gbeg);
  for (int g0 = gbeg; g0 < gend; g0 += KG) {
    __syncthreads();
#pragma unroll
    for (int u = 0; u < WI; u++) {
      const int it = tid + u * NT, r = it % BN, k = it / BN;
      if (it >= KG * BN) continue;
      put8(&Ws[k * 8 * BN + r], BN, wr[u]);
#pragma unroll
      for (int h = 0; h < NS; h++) Wd[k][h][r] = ws[u][h];
    }
#pragma unroll
    for (int u = 0; u < XI; u++) {
      const int it = tid + u * NT, r = it % BM, k = it / BM;
      if (it >= KG * BM) continue;
      put8(&Xs[k * 8 * BM + r], BM, xr[u]);
      Xd[k][r] = xsr[u];
    }
    __syncthreads();
    if (g0 + KG < gend) fetch(g0 + KG);
#pragma unroll
    for (int k = 0; k < KG; k++) {
      float xd[TM];
#pragma unroll
      for (int i = 0; i < TM; i++) xd[i] = Xd[k][tm * TM + i];
      // G = 16: the two halves of a group of 32 have their own weight scale
#pragma unroll
      for (int h = 0; h < NS; h++) {
        int s[TM][TN];
#pragma unroll
        for (int i = 0; i < TM; i++)
#pragma unroll
          for (int j = 0; j < TN; j++) s[i][j] = DP_SBIAS;
#pragma unroll
        for (int w = h * (8 / NS); w < (h + 1) * (8 / NS); w++) {
          int a[TM], b[TN];
#pragma unroll
          for (int i = 0; i < TM; i += 4)
            *reinterpret_cast<int4*>(a + i) = *reinterpret_cast<const int4*>(
                &Xs[(k * 8 + w) * BM + tm * TM + i]);
#pragma unroll
          for (int j = 0; j < TN; j += 4)
            *reinterpret_cast<int4*>(b + j) = *reinterpret_cast<const int4*>(
                &Ws[(k * 8 + w) * BN + tn * TN + j]);
#pragma unroll
          for (int i = 0; i < TM; i++)
#pragma unroll
            for (int j = 0; j < TN; j++) s[i][j] = dp4a_s8(a[i], b[j], s[i][j]);
        }
#pragma unroll
        for (int j = 0; j < TN; j++) {
          const float wd = Wd[k][h][tn * TN + j];
#pragma unroll
          for (int i = 0; i < TM; i++)
            acc[i][j] = fmaf(__int_as_float(s[i][j]) - DP_SBIAS_F, xd[i] * wd,
                             acc[i][j]);
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < TM; i++) {
    const int m = m0 + tm * TM + i;
    if (m >= M) continue;
#pragma unroll
    for (int j = 0; j < TN; j++) {
      const int n = n0 + tn * TN + j;
      if (n >= N) continue;
      if (part)
        part[((long long)blockIdx.z * M + m) * N + n] = acc[i][j];
      else
        y[(long long)m * N + n] = __float2half_rn(acc[i][j]);
    }
  }
}

// y[i] = sum over the ks parts, in order
__global__ void dq_reduce_kernel(const float* __restrict__ part,
                                 __half* __restrict__ y, long long n, int ks) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += (long long)gridDim.x * blockDim.x) {
    float v = part[i];
    for (int z = 1; z < ks; z++) v += part[z * n + i];
    y[i] = __float2half_rn(v);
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

// y[M, N] (fp16, contiguous) = round_q8(x[M, K]) . (codes * scales)^T with
// DP4A (see dq_dp4a_kernel); x: fp16, contiguous, 16-byte aligned; G = 32 only
void dq_dp4a(const at::Tensor& codes, const at::Tensor& scales,
             const at::Tensor& x, at::Tensor& y) {
  check_w(codes, scales, 32);
  const int64_t n = codes.size(0), k = codes.size(1);
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 2 &&
                  x.size(1) == k && x.is_contiguous(),
              "x: fp16 [M, K] contiguous CUDA");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(codes.data_ptr()) % 16 == 0,
              "x and codes must be 16-byte aligned");
  const int64_t m = x.size(0);
  TORCH_CHECK(y.is_cuda() && y.scalar_type() == at::kHalf && y.dim() == 2 &&
                  y.size(0) == m && y.size(1) == n && y.is_contiguous(),
              "y: fp16 [M, N] contiguous");
  if (m == 0 || n == 0) return;
  const at::cuda::CUDAGuard guard(codes.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const int64_t ng = k / 32;
  auto xq = at::empty({m, ng * 8}, x.options().dtype(at::kInt));
  auto xs = at::empty({m, ng}, x.options().dtype(at::kFloat));
  uint4* q = reinterpret_cast<uint4*>(xq.data_ptr());
  dq_quantize_x_kernel<<<(unsigned)((m * ng + 127) / 128), 128, 0, st>>>(
      reinterpret_cast<const __half*>(x.data_ptr()), q, xs.data_ptr<float>(),
      m * ng, (int)ng, k);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  const dim3 grid((unsigned)((m + DP_BM - 1) / DP_BM),
                  (unsigned)((n + DP_BN - 1) / DP_BN));
  dq_dp4a_kernel<<<grid, (DP_BM / DP_TM) * (DP_BN / DP_TN), 0, st>>>(
      codes.data_ptr<int8_t>(),
      reinterpret_cast<const __half*>(scales.data_ptr()), q,
      xs.data_ptr<float>(), reinterpret_cast<__half*>(y.data_ptr()), (int)m,
      (int)n, (int)ng);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// y[M, N] (fp16) = round_q8(x[M, K]) . (codes * scales)^T with
// dq_decode_kernel. Allocates nothing: xq (int32), xs and part (fp32) are the
// caller's scratch; M rows beyond what it holds run as further chunks. bm: tile
// tokens (16 or 32). ks: blocks that share K (> 1 needs part).
void dq_decode(const at::Tensor& codes, const at::Tensor& scales, int64_t g,
               const at::Tensor& x, at::Tensor& y, at::Tensor& xq,
               at::Tensor& xs, at::Tensor& part, int64_t bm, int64_t ks) {
  check_w(codes, scales, g);
  const int64_t n = codes.size(0), k = codes.size(1), ng = k / 32;
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 2 &&
                  x.size(1) == k && x.stride(1) == 1 && x.stride(0) % 8 == 0,
              "x: fp16 [M, K], unit inner stride, row stride % 8");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(codes.data_ptr()) % 16 == 0,
              "x and codes must be 16-byte aligned");
  const int64_t m = x.size(0);
  TORCH_CHECK(y.is_cuda() && y.scalar_type() == at::kHalf && y.dim() == 2 &&
                  y.size(0) == m && y.size(1) == n && y.is_contiguous(),
              "y: fp16 [M, N] contiguous");
  TORCH_CHECK(bm == 16 || bm == 32, "bm must be 16 or 32");
  TORCH_CHECK(ks >= 1 && ks <= ng, "ks must be in [1, K / 32]");
  if (m == 0 || n == 0) return;
  TORCH_CHECK(xq.is_cuda() && xq.scalar_type() == at::kInt &&
                  xq.is_contiguous() && xs.is_cuda() &&
                  xs.scalar_type() == at::kFloat && xs.is_contiguous() &&
                  part.is_cuda() && part.scalar_type() == at::kFloat &&
                  part.is_contiguous(),
              "scratch: xq int32, xs and part fp32, contiguous CUDA");
  int64_t chunk = std::min(xq.numel() / (8 * ng), xs.numel() / ng);
  if (ks > 1) chunk = std::min(chunk, part.numel() / (ks * n));
  TORCH_CHECK(chunk >= 1, "scratch too small for one token");
  const at::cuda::CUDAGuard guard(codes.device());
  auto st = at::cuda::getCurrentCUDAStream();
  uint4* q = reinterpret_cast<uint4*>(xq.data_ptr());
  float* xsp = xs.data_ptr<float>();
  float* pp = ks > 1 ? part.data_ptr<float>() : nullptr;
  const int8_t* c = codes.data_ptr<int8_t>();
  for (int64_t m0 = 0; m0 < m; m0 += chunk) {
    const int64_t mc = std::min(chunk, m - m0);
    const __half* xp =
        reinterpret_cast<const __half*>(x.data_ptr()) + m0 * x.stride(0);
    __half* yp = reinterpret_cast<__half*>(y.data_ptr()) + m0 * n;
    dq_quantize_x_kernel<<<(unsigned)((mc * ng + 127) / 128), 128, 0, st>>>(
        xp, q, xsp, mc * ng, (int)ng, x.stride(0));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const dim3 grid((unsigned)((mc + bm - 1) / bm),
                    (unsigned)((n + DEC_BN - 1) / DEC_BN), (unsigned)ks);
#define DQ_DECODE(NS_, ST_, BM_, KG_)                                         \
  dq_decode_kernel<NS_, BM_, KG_>                                             \
      <<<grid, (BM_ / DEC_TM) * (DEC_BN / DEC_TN), 0, st>>>(                  \
          c, reinterpret_cast<const ST_*>(scales.data_ptr()), q, xsp, yp, pp, \
          (int)mc, (int)n, (int)ng)
    if (g == 32) {
      if (bm == 16)
        DQ_DECODE(1, __half, 16, 2);
      else
        DQ_DECODE(1, __half, 32, 4);
    } else {
      if (bm == 16)
        DQ_DECODE(2, float, 16, 2);
      else
        DQ_DECODE(2, float, 32, 4);
    }
#undef DQ_DECODE
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (ks > 1) {
      const int64_t e = mc * n;
      dq_reduce_kernel<<<(unsigned)std::min<int64_t>((e + 255) / 256, 1920),
                         256, 0, st>>>(pp, yp, e, (int)ks);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("dq_small", &dq_small);
  m.def("dq_dequant", &dq_dequant);
  m.def("dq_embed", &dq_embed);
  m.def("dq_dp4a", &dq_dp4a);
  m.def("dq_decode", &dq_decode);
}

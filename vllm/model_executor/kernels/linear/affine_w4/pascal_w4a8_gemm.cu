// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// W4A8 DP4A kernels for group-quantized affine 4-bit weights (sm_61 and up).
//
// Weight format ("affine W4", K-packed): for output row n and input column k
//   w[n, k] = (q[n, k] + offset[n, g]) * scale[n, g],   g = k / G,
// q in [0, 15], two codes per byte (even column in the low nibble), offset and
// scale fp16.  Activations are quantized per token to symmetric int8.  Then
//   y[m, n] = sa[m] * sum_g scale[n, g] * (dot_g(qa[m], q[n]) + offset[n, g] *
//   sum_g(qa[m]))
// where dot_g is an exact int32 DP4A dot product over the group and the group
// sum of the int8 activations absorbs the fractional zero point.  Nothing is
// rounded between the int8 grid and the final fp32 combine: the int32 sums are
// accumulated over a whole group and folded into fp32 once per group.
//
// Weight layout: the codes are interleaved in tiles of 32 output rows so that a
// warp reading one 16-byte chunk of 32 columns for 32 consecutive rows touches
// 512 contiguous bytes: wt[tile][chunk][row % 32] (int4), and the fp16
// (scale, offset) pairs follow the same tiling: so[tile][group][row % 32].
//
// Activation layout: the quantizer writes each 8 consecutive columns permuted
// to [0 2 4 6 | 1 3 5 7], so that "even nibbles" and "odd nibbles" of a 32-bit
// word of packed weights pair with whole 32-bit words of activations: the codes
// are consumed straight from the packed bytes, with no per-element shuffling.
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

namespace {

constexpr int kChunk = 32;  // columns per 16-byte chunk of packed weights
constexpr unsigned kNibbleMask = 0x0F0F0F0Fu;

// ---------------------------------------------------------------------------
// Dynamic per-token int8 activation quantization.
//   scale  = fp16(max(amax / 127, 2^-24)), q = rint(x / scale) clamped to
//   [-127, 127].
// Outputs: q (permuted, see above), scale (fp32 holding the fp16 value) and
// per-32-column sums of q (int32).
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void quant_act_kernel(const scalar_t* __restrict__ x,
                                 int8_t* __restrict__ q,
                                 float* __restrict__ scale_out,
                                 int* __restrict__ sums, int K,
                                 int group_blocks /* group_size / 8 */) {
  const int row = blockIdx.x;
  const scalar_t* xr = x + (size_t)row * K;
  const int nblk = K / 8;

  float amax = 0.f;
  for (int b = threadIdx.x; b < nblk; b += blockDim.x) {
#pragma unroll
    for (int j = 0; j < 8; j++)
      amax = fmaxf(amax, fabsf(static_cast<float>(xr[b * 8 + j])));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  __shared__ float warp_max[32];
  __shared__ float s_scale;
  if ((threadIdx.x & 31) == 0) warp_max[threadIdx.x >> 5] = amax;
  __syncthreads();
  if (threadIdx.x == 0) {
    float m = 0.f;
    for (int w = 0; w < (blockDim.x >> 5); w++) m = fmaxf(m, warp_max[w]);
    // 2^-24 is the smallest fp16 subnormal; the scale is rounded to fp16.
    float s = fmaxf(m / 127.f, 5.9604644775390625e-08f);
    s = __half2float(__float2half_rn(s));
    s_scale = s;
    scale_out[row] = s;
  }
  __syncthreads();
  const float inv = s_scale;

  // Round up to whole warps so the shuffles below see every lane; a group
  // (at most 32 consecutive 8-column blocks) never straddles a warp.
  const int nblk_pad = (nblk + 31) & ~31;
  const int ngroups = nblk / group_blocks;
  for (int b = threadIdx.x; b < nblk_pad; b += blockDim.x) {
    int v[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      int qi = 0;
      if (b < nblk) {
        float t = rintf(static_cast<float>(xr[b * 8 + j]) / inv);
        qi = static_cast<int>(fminf(fmaxf(t, -127.f), 127.f));
      }
      v[j] = qi;
    }
    if (b < nblk) {
      unsigned even = (v[0] & 0xFF) | ((v[2] & 0xFF) << 8) |
                      ((v[4] & 0xFF) << 16) | ((unsigned)(v[6] & 0xFF) << 24);
      unsigned odd = (v[1] & 0xFF) | ((v[3] & 0xFF) << 8) |
                     ((v[5] & 0xFF) << 16) | ((unsigned)(v[7] & 0xFF) << 24);
      unsigned* qr = reinterpret_cast<unsigned*>(q + (size_t)row * K) + b * 2;
      qr[0] = even;
      qr[1] = odd;
    }
    int s = v[0] + v[1] + v[2] + v[3] + v[4] + v[5] + v[6] + v[7];
    for (int o = 1; o < group_blocks; o <<= 1)
      s += __shfl_xor_sync(0xffffffffu, s, o);
    if (b < nblk && (b % group_blocks) == 0)
      sums[(size_t)row * ngroups + b / group_blocks] = s;
  }
}

// Single-pass variant for fp16 rows of up to 8 * 256 * NV columns: each thread
// keeps its NV 8-column vectors in registers, so the row is read from memory
// once.
template <int NV>
__global__ void __launch_bounds__(256)
    quant_act_fp16_kernel(const __half* __restrict__ x, int8_t* __restrict__ q,
                          float* __restrict__ scale_out, int* __restrict__ sums,
                          int K, int group_blocks) {
  const int row = blockIdx.x;
  const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)row * K);
  const int nblk = K / 8;
  float v[NV][8];
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < NV; i++) {
    const int b = threadIdx.x + i * 256;
    uint4 a = make_uint4(0, 0, 0, 0);
    if (b < nblk) a = __ldg(xr + b);
    const __half2* h = reinterpret_cast<const __half2*>(&a);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float2 f = __half22float2(h[j]);
      v[i][2 * j] = f.x;
      v[i][2 * j + 1] = f.y;
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  __shared__ float warp_max[8];
  __shared__ float s_scale;
  if ((threadIdx.x & 31) == 0) warp_max[threadIdx.x >> 5] = amax;
  __syncthreads();
  if (threadIdx.x == 0) {
    float m = 0.f;
#pragma unroll
    for (int w = 0; w < 8; w++) m = fmaxf(m, warp_max[w]);
    float s = fmaxf(m / 127.f, 5.9604644775390625e-08f);
    s = __half2float(__float2half_rn(s));
    s_scale = s;
    scale_out[row] = s;
  }
  __syncthreads();
  const float inv = s_scale;
  const int ngroups = nblk / group_blocks;
#pragma unroll
  for (int i = 0; i < NV; i++) {
    const int b = threadIdx.x + i * 256;
    int qv[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      int qi = 0;
      if (b < nblk) {
        const float t = rintf(v[i][j] / inv);
        qi = static_cast<int>(fminf(fmaxf(t, -127.f), 127.f));
      }
      qv[j] = qi;
    }
    if (b < nblk) {
      const unsigned even = (qv[0] & 0xFF) | ((qv[2] & 0xFF) << 8) |
                            ((qv[4] & 0xFF) << 16) |
                            ((unsigned)(qv[6] & 0xFF) << 24);
      const unsigned odd = (qv[1] & 0xFF) | ((qv[3] & 0xFF) << 8) |
                           ((qv[5] & 0xFF) << 16) |
                           ((unsigned)(qv[7] & 0xFF) << 24);
      reinterpret_cast<uint2*>(q + (size_t)row * K)[b] = make_uint2(even, odd);
    }
    int sm = qv[0] + qv[1] + qv[2] + qv[3] + qv[4] + qv[5] + qv[6] + qv[7];
    for (int o = 1; o < group_blocks; o <<= 1)
      sm += __shfl_xor_sync(0xffffffffu, sm, o);
    if (b < nblk && (b % group_blocks) == 0)
      sums[(size_t)row * ngroups + b / group_blocks] = sm;
  }
}

// ---------------------------------------------------------------------------
// One 32-column chunk: exact int32 dot of the activation chunk (two int4 =
// 32 int8, permuted) against the unpacked nibbles of one int4 of weights.
// ---------------------------------------------------------------------------
__device__ __forceinline__ int chunk_dot(const int4& a0, const int4& a1,
                                         const int4& w) {
  int d = 0;
  d = __dp4a(a0.x, (int)((unsigned)w.x & kNibbleMask), d);
  d = __dp4a(a0.y, (int)(((unsigned)w.x >> 4) & kNibbleMask), d);
  d = __dp4a(a0.z, (int)((unsigned)w.y & kNibbleMask), d);
  d = __dp4a(a0.w, (int)(((unsigned)w.y >> 4) & kNibbleMask), d);
  d = __dp4a(a1.x, (int)((unsigned)w.z & kNibbleMask), d);
  d = __dp4a(a1.y, (int)(((unsigned)w.z >> 4) & kNibbleMask), d);
  d = __dp4a(a1.z, (int)((unsigned)w.w & kNibbleMask), d);
  d = __dp4a(a1.w, (int)(((unsigned)w.w >> 4) & kNibbleMask), d);
  return d;
}

__device__ __forceinline__ float2 unpack_so(unsigned so) {
  __half2 h = *reinterpret_cast<__half2*>(&so);
  return __half22float2(h);  // x = scale, y = offset
}

// ---------------------------------------------------------------------------
// Decode GEMV (small M).  A block of 4 warps owns NG tiles of 32 output rows
// and MT tokens; every lane owns one row per tile, so weight loads are fully
// coalesced, activation loads are warp-uniform, and no cross-lane reduction is
// needed inside a group.  The four warps split the quantization groups of K and
// are combined through shared memory.
// ---------------------------------------------------------------------------
constexpr int kWarps = 4;

template <int MT, int NG, int CPG, int TB>  // TB: chunks fetched per batch
__global__ void __launch_bounds__(kWarps * 32)
    gemv_tiled(const int4* __restrict__ A, const int4* __restrict__ Wt,
               const int* __restrict__ S, const unsigned* __restrict__ SOt,
               half* __restrict__ C, const float* __restrict__ sa, int M, int N,
               int ntiles, int ngroups) {
  __shared__ float red[kWarps][MT * NG][32];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int tile0 = blockIdx.x * NG;
  const int m0 = blockIdx.y * MT;
  const int KC = ngroups * CPG;

  float acc[MT][NG];
#pragma unroll
  for (int m = 0; m < MT; m++)
#pragma unroll
    for (int j = 0; j < NG; j++) acc[m][j] = 0.f;

  for (int grp = wid; grp < ngroups; grp += kWarps) {
    int dp[MT][NG];
#pragma unroll
    for (int m = 0; m < MT; m++)
#pragma unroll
      for (int j = 0; j < NG; j++) dp[m][j] = 0;
#pragma unroll
    for (int t0 = 0; t0 < CPG; t0 += TB) {
      int4 w[TB][NG];
#pragma unroll
      for (int t = 0; t < TB; t++)
#pragma unroll
        for (int j = 0; j < NG; j++) {
          const int tile = min(tile0 + j, ntiles - 1);
          w[t][j] =
              __ldcs(Wt + ((size_t)tile * KC + grp * CPG + t0 + t) * 32 + lane);
        }
#pragma unroll
      for (int t = 0; t < TB; t++) {
#pragma unroll
        for (int m = 0; m < MT; m++) {
          const int mr = min(m0 + m, M - 1);
          const int4 a0 = __ldg(A + ((size_t)mr * KC + grp * CPG + t0 + t) * 2);
          const int4 a1 =
              __ldg(A + ((size_t)mr * KC + grp * CPG + t0 + t) * 2 + 1);
#pragma unroll
          for (int j = 0; j < NG; j++) dp[m][j] += chunk_dot(a0, a1, w[t][j]);
        }
      }
    }
    float2 so[NG];
#pragma unroll
    for (int j = 0; j < NG; j++) {
      const int tile = min(tile0 + j, ntiles - 1);
      so[j] =
          unpack_so(__ldg(SOt + ((size_t)tile * ngroups + grp) * 32 + lane));
    }
#pragma unroll
    for (int m = 0; m < MT; m++) {
      const float s =
          (float)__ldg(S + (size_t)min(m0 + m, M - 1) * ngroups + grp);
#pragma unroll
      for (int j = 0; j < NG; j++)
        acc[m][j] = fmaf(so[j].x, fmaf(so[j].y, s, (float)dp[m][j]), acc[m][j]);
    }
  }
#pragma unroll
  for (int m = 0; m < MT; m++)
#pragma unroll
    for (int j = 0; j < NG; j++) red[wid][m * NG + j][lane] = acc[m][j];
  __syncthreads();
  if (wid == 0) {
#pragma unroll
    for (int m = 0; m < MT; m++) {
      if (m0 + m >= M) break;
#pragma unroll
      for (int j = 0; j < NG; j++) {
        float v = 0.f;
#pragma unroll
        for (int w2 = 0; w2 < kWarps; w2++) v += red[w2][m * NG + j][lane];
        const int n = (tile0 + j) * 32 + lane;
        if (n < N)
          C[(size_t)(m0 + m) * N + n] = __float2half_rn(v * sa[m0 + m]);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Decode GEMV with the activations staged through shared memory.  The block's
// four warps work on four consecutive groups at a time: the slab of MT tokens x
// four groups is copied to shared memory once, and every lane then reads it by
// fixed offsets (a warp-wide broadcast).  The weights of the slab are requested
// before the copy so that their latency hides behind it.
// ---------------------------------------------------------------------------
template <int MT, int NG, int CPG>
__global__ void __launch_bounds__(kWarps * 32)
    gemv_smem(const int4* __restrict__ A, const int4* __restrict__ Wt,
              const int* __restrict__ S, const unsigned* __restrict__ SOt,
              half* __restrict__ C, const float* __restrict__ sa, int M, int N,
              int ntiles, int ngroups) {
  constexpr int kSlabInt4 = kWarps * CPG * 2;  // int4 per token per slab
  __shared__ int4 sact[MT][kSlabInt4];
  __shared__ float red[kWarps][MT * NG][32];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int tile0 = blockIdx.x * NG;
  const int m0 = blockIdx.y * MT;
  const int KC = ngroups * CPG;

  float acc[MT][NG];
#pragma unroll
  for (int m = 0; m < MT; m++)
#pragma unroll
    for (int j = 0; j < NG; j++) acc[m][j] = 0.f;

  for (int slab = 0; slab * kWarps < ngroups; slab++) {
    const int grp = slab * kWarps + wid;
    int4 w[CPG][NG];
    if (grp < ngroups) {
#pragma unroll
      for (int t = 0; t < CPG; t++)
#pragma unroll
        for (int j = 0; j < NG; j++) {
          const int tile = min(tile0 + j, ntiles - 1);
          w[t][j] =
              __ldcs(Wt + ((size_t)tile * KC + grp * CPG + t) * 32 + lane);
        }
    }
    // Copy the activations of this slab; rows past M repeat the last token.
    for (int i = threadIdx.x; i < MT * kSlabInt4; i += kWarps * 32) {
      const int m = i / kSlabInt4, c = i % kSlabInt4;
      const int col = slab * kSlabInt4 + c;  // int4 index within the row
      int4 v = make_int4(0, 0, 0, 0);
      if (col < KC * 2)
        v = __ldg(A + (size_t)min(m0 + m, M - 1) * KC * 2 + col);
      sact[m][c] = v;
    }
    __syncthreads();
    if (grp < ngroups) {
      int dp[MT][NG];
#pragma unroll
      for (int m = 0; m < MT; m++)
#pragma unroll
        for (int j = 0; j < NG; j++) dp[m][j] = 0;
#pragma unroll
      for (int t = 0; t < CPG; t++) {
#pragma unroll
        for (int m = 0; m < MT; m++) {
          const int4 a0 = sact[m][wid * CPG * 2 + t * 2];
          const int4 a1 = sact[m][wid * CPG * 2 + t * 2 + 1];
#pragma unroll
          for (int j = 0; j < NG; j++) dp[m][j] += chunk_dot(a0, a1, w[t][j]);
        }
      }
      float2 so[NG];
#pragma unroll
      for (int j = 0; j < NG; j++) {
        const int tile = min(tile0 + j, ntiles - 1);
        so[j] =
            unpack_so(__ldg(SOt + ((size_t)tile * ngroups + grp) * 32 + lane));
      }
#pragma unroll
      for (int m = 0; m < MT; m++) {
        const float s =
            (float)__ldg(S + (size_t)min(m0 + m, M - 1) * ngroups + grp);
#pragma unroll
        for (int j = 0; j < NG; j++)
          acc[m][j] =
              fmaf(so[j].x, fmaf(so[j].y, s, (float)dp[m][j]), acc[m][j]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int m = 0; m < MT; m++)
#pragma unroll
    for (int j = 0; j < NG; j++) red[wid][m * NG + j][lane] = acc[m][j];
  __syncthreads();
  if (wid == 0) {
#pragma unroll
    for (int m = 0; m < MT; m++) {
      if (m0 + m >= M) break;
#pragma unroll
      for (int j = 0; j < NG; j++) {
        float v = 0.f;
#pragma unroll
        for (int w2 = 0; w2 < kWarps; w2++) v += red[w2][m * NG + j][lane];
        const int n = (tile0 + j) * 32 + lane;
        if (n < N)
          C[(size_t)(m0 + m) * N + n] = __float2half_rn(v * sa[m0 + m]);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Weight-only (W4A16) GEMV: fp32 FMA arithmetic over the same interleaved
// tiles, for GPUs whose fp16 and tensor-core rates are poor.  Activations are
// staged as fp32 in shared memory; per group
//   y += scale * (sum_k a_k * q_k + offset * sum_k a_k).
// ---------------------------------------------------------------------------
template <typename scalar_t, int MT, int NG, int GS>
__global__ void __launch_bounds__(kWarps * 32)
    gemv_f32(const scalar_t* __restrict__ X, const int4* __restrict__ Wt,
             const unsigned* __restrict__ SOt, scalar_t* __restrict__ C, int M,
             int N, int K, int ntiles, int ngroups) {
  constexpr int kSlab = kWarps * GS;  // columns per slab
  constexpr int CPG = GS / kChunk;
  __shared__ __align__(16) float sact[MT][kSlab];
  __shared__ float red[kWarps][MT * NG][32];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int tile0 = blockIdx.x * NG;
  const int m0 = blockIdx.y * MT;
  const int KC = ngroups * CPG;

  float acc[MT][NG];
#pragma unroll
  for (int m = 0; m < MT; m++)
#pragma unroll
    for (int j = 0; j < NG; j++) acc[m][j] = 0.f;

  for (int slab = 0; slab * kWarps < ngroups; slab++) {
    const int grp = slab * kWarps + wid;
    for (int i = threadIdx.x; i < MT * kSlab; i += kWarps * 32) {
      const int m = i / kSlab, c = i % kSlab;
      const int col = slab * kSlab + c;
      sact[m][c] =
          col < K ? static_cast<float>(X[(size_t)min(m0 + m, M - 1) * K + col])
                  : 0.f;
    }
    __syncthreads();
    if (grp < ngroups) {
      float dot[MT][NG];
#pragma unroll
      for (int m = 0; m < MT; m++)
#pragma unroll
        for (int j = 0; j < NG; j++) dot[m][j] = 0.f;
#pragma unroll 2
      for (int t = 0; t < CPG; t++) {
        // 32 codes per tile row as floats: word k holds columns 8k..8k+7, two
        // per byte.  The activations are read once for all NG rows.
        float q[NG][32];
#pragma unroll
        for (int j = 0; j < NG; j++) {
          const int tile = min(tile0 + j, ntiles - 1);
          const int4 w =
              __ldcs(Wt + ((size_t)tile * KC + grp * CPG + t) * 32 + lane);
          const unsigned wv[4] = {(unsigned)w.x, (unsigned)w.y, (unsigned)w.z,
                                  (unsigned)w.w};
#pragma unroll
          for (int k = 0; k < 4; k++)
#pragma unroll
            for (int b = 0; b < 4; b++) {
              q[j][8 * k + 2 * b] = (float)((wv[k] >> (8 * b)) & 0xF);
              q[j][8 * k + 2 * b + 1] = (float)((wv[k] >> (8 * b + 4)) & 0xF);
            }
        }
#pragma unroll
        for (int m = 0; m < MT; m++) {
          const float4* a4 =
              reinterpret_cast<const float4*>(&sact[m][wid * GS + t * kChunk]);
          float d[NG];
#pragma unroll
          for (int j = 0; j < NG; j++) d[j] = dot[m][j];
#pragma unroll
          for (int v = 0; v < 8; v++) {
            const float4 a = a4[v];
#pragma unroll
            for (int j = 0; j < NG; j++) {
              d[j] = fmaf(a.x, q[j][4 * v], d[j]);
              d[j] = fmaf(a.y, q[j][4 * v + 1], d[j]);
              d[j] = fmaf(a.z, q[j][4 * v + 2], d[j]);
              d[j] = fmaf(a.w, q[j][4 * v + 3], d[j]);
            }
          }
#pragma unroll
          for (int j = 0; j < NG; j++) dot[m][j] = d[j];
        }
      }
      float2 so[NG];
#pragma unroll
      for (int j = 0; j < NG; j++) {
        const int tile = min(tile0 + j, ntiles - 1);
        so[j] =
            unpack_so(__ldg(SOt + ((size_t)tile * ngroups + grp) * 32 + lane));
      }
#pragma unroll
      for (int m = 0; m < MT; m++) {
        // Sum of this token's activations over the group: the lanes split the
        // columns, a butterfly shuffle gives every lane the total.
        float gs = 0.f;
#pragma unroll
        for (int c = lane; c < GS; c += 32) gs += sact[m][wid * GS + c];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
          gs += __shfl_xor_sync(0xffffffffu, gs, o);
#pragma unroll
        for (int j = 0; j < NG; j++)
          acc[m][j] = fmaf(so[j].x, fmaf(so[j].y, gs, dot[m][j]), acc[m][j]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int m = 0; m < MT; m++)
#pragma unroll
    for (int j = 0; j < NG; j++) red[wid][m * NG + j][lane] = acc[m][j];
  __syncthreads();
  if (wid == 0) {
#pragma unroll
    for (int m = 0; m < MT; m++) {
      if (m0 + m >= M) break;
#pragma unroll
      for (int j = 0; j < NG; j++) {
        float v = 0.f;
#pragma unroll
        for (int w2 = 0; w2 < kWarps; w2++) v += red[w2][m * NG + j][lane];
        const int n = (tile0 + j) * 32 + lane;
        if (n < N) C[(size_t)(m0 + m) * N + n] = static_cast<scalar_t>(v);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Tile kernel (prefill and mid-size batches): BM tokens x BN output rows per
// block, BN/8 x 16 threads, each thread a (BM / 16) x 8 register tile.  K
// advances 64 columns per step through shared memory with the weight nibbles
// unpacked to int8 words.  int32 partial sums are folded into fp32 at every
// group boundary.
// ---------------------------------------------------------------------------
constexpr int kBKW = 16;  // int32 words (= 64 columns) per step

template <int GW, int BM, int kBN>  // GW: words (4 columns) per quantization group
__global__ void __launch_bounds__(2 * kBN, 2)
    gemm_tile(const int4* __restrict__ A, const int4* __restrict__ W,
              const int* __restrict__ S32, const unsigned* __restrict__ SO,
              half* __restrict__ C, const float* __restrict__ sa, int M, int N,
              int KC, int ngroups) {
  constexpr int kLDB = kBN + 4;
  constexpr int cols = kBN / 8;
  constexpr bool two_a = BM * 4 > 2 * kBN;
  constexpr int TM = BM / 16;
  constexpr int LDA = BM + 4;
  __shared__ __align__(16) int sA[2][kBKW][LDA];
  __shared__ __align__(16) int sB[2][kBKW][kLDB];
  const int t = threadIdx.x;
  const int tx = t % cols, ty = t / cols;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * kBN;
  const int K4 = KC * 2;  // int4 per activation row

  // Loader mapping: activations BM rows x 4 int4 (the first BM * 4 threads);
#if __CUDA_ARCH__ == 610
  // weights BN rows x 2 int4 of nibbles (one per thread).
  // Two adjacent 16-byte vectors per row still fill each sector.
  // The two half warps land 4*LDA = 16 (mod 32) banks apart.
  const int ar = (t >> 6) * 16 + (t & 15), ac = (t >> 4) & 3;
  const bool a_loader = t < BM * 4;
  // A warp now writes 32 distinct banks at each unpack step. Previously
  // lanes 2*i and 2*i+1 wrote words 8*kLDB apart (same bank).
  const int wr = t % kBN, wh = t / kBN;
#else
  // weights BN rows x 2 int4 of nibbles (one per thread).
  const int ar = t >> 2, ac = t & 3;
  const bool a_loader = t < BM * 4;
  const int wr = t >> 1, wh = t & 1;
#endif
  const int4* gA = A + (size_t)min(m0 + ar, M - 1) * K4 + ac;
  const int wrow = min(n0 + wr, N - 1);
  const int4* gW = W + ((size_t)(wrow >> 5) * KC + wh) * 32 + (wrow & 31);

  float accf[TM][8];
  int acci[TM][8];
#pragma unroll
  for (int i = 0; i < TM; i++)
#pragma unroll
    for (int j = 0; j < 8; j++) {
      accf[i][j] = 0.f;
      acci[i][j] = 0;
    }

  const int nsteps = KC / 2;  // 64 columns per step
  int4 pa = make_int4(0, 0, 0, 0);
  if (a_loader) pa = __ldg(gA);
  // The narrower CTA needs two vectors per thread for 64 input rows.
  int4 pa2;
  const int4* gA2 = A + (size_t)min(m0 + ar + 32, M - 1) * K4 + ac;
  if constexpr (two_a) pa2 = __ldg(gA2);
  int4 pw = __ldg(gW);
  auto store_tile = [&](int buf) {
    if (a_loader) {
      int* da = &sA[buf][ac * 4][ar];
      da[0] = pa.x;
      da[LDA] = pa.y;
      da[2 * LDA] = pa.z;
      da[3 * LDA] = pa.w;
      if constexpr (two_a) {
        da[32] = pa2.x;
        da[32 + LDA] = pa2.y;
        da[32 + 2 * LDA] = pa2.z;
        da[32 + 3 * LDA] = pa2.w;
      }
    }
    // 32 columns of nibbles -> 8 words: (even, odd) per 8-column block.
    int* db = &sB[buf][wh * 8][wr];
    const unsigned wv[4] = {(unsigned)pw.x, (unsigned)pw.y, (unsigned)pw.z,
                            (unsigned)pw.w};
#pragma unroll
    for (int j = 0; j < 4; j++) {
      db[(2 * j) * kLDB] = (int)(wv[j] & kNibbleMask);
      db[(2 * j + 1) * kLDB] = (int)((wv[j] >> 4) & kNibbleMask);
    }
  };
  // Folds the int32 sums of group `grp` into fp32 and restarts them.
  auto fold = [&](int grp) {
    float2 so[8];
#if __CUDA_ARCH__ == 610
    // w4a8_pack pads the tail to 32 rows. Read four adjacent scale pairs
    // at a time, clamping whole tiles for the inactive output lanes.
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int n = n0 + h * kBN / 2 + tx * 4;
      const int tile = min(n >> 5, (N - 1) >> 5);
      const auto* src = SO + ((size_t)tile * ngroups + grp) * 32 + (n & 31);
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(src));
      so[4 * h] = unpack_so(v.x);
      so[4 * h + 1] = unpack_so(v.y);
      so[4 * h + 2] = unpack_so(v.z);
      so[4 * h + 3] = unpack_so(v.w);
    }
#else
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int n =
          min(n0 + (j < 4 ? tx * 4 + j : kBN / 2 + tx * 4 + (j - 4)), N - 1);
      so[j] = unpack_so(
          __ldg(SO + ((size_t)(n >> 5) * ngroups + grp) * 32 + (n & 31)));
    }
#endif
#pragma unroll
    for (int i = 0; i < TM; i++) {
      const int m = min(m0 + ty * TM + i, M - 1);
      const float gs = (float)__ldg(S32 + (size_t)m * ngroups + grp);
#pragma unroll
      for (int j = 0; j < 8; j++) {
        accf[i][j] =
            fmaf(so[j].x, fmaf(so[j].y, gs, (float)acci[i][j]), accf[i][j]);
        acci[i][j] = 0;
      }
    }
  };
  store_tile(0);
  __syncthreads();

#if __CUDA_ARCH__ == 610
  // Expose both halves of the shared double buffer to the scheduler.
#pragma unroll (GW == 64 && BM == 64 && kBN == 128 ? 2 : 1)
#endif
  for (int s = 0; s < nsteps; s++) {
    const int cur = s & 1, nxt = cur ^ 1;
    if (s + 1 < nsteps) {
      if (a_loader) pa = __ldg(gA + (size_t)(s + 1) * 4);
      if constexpr (two_a) pa2 = __ldg(gA2 + (size_t)(s + 1) * 4);
      pw = __ldg(gW + (size_t)(s + 1) * 2 * 32);
    }
#pragma unroll
    for (int k = 0; k < kBKW; k++) {
      int av[TM];
#pragma unroll
      for (int i = 0; i < TM; i++) av[i] = sA[cur][k][ty * TM + i];
      const int4 b0 = *reinterpret_cast<const int4*>(&sB[cur][k][tx * 4]);
      const int4 b1 = *reinterpret_cast<const int4*>(&sB[cur][k][kBN / 2 + tx * 4]);
      const int bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
      for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < 8; j++)
          acci[i][j] = __dp4a(av[i], bv[j], acci[i][j]);
      // Groups of 8 words (32 columns) end inside a step: fold twice per step.
      if constexpr (GW == 8) {
        if (k == 7 || k == 15) fold(s * 2 + (k >> 3));
      }
    }
    // Larger groups end on step boundaries.
    if constexpr (GW >= 16) {
      constexpr int SPG = GW / kBKW;  // steps per group
      if ((s + 1) % SPG == 0) fold(s / SPG);
    }
    if (s + 1 < nsteps) store_tile(nxt);
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < TM; i++) {
    const int m = m0 + ty * TM + i;
    if (m >= M) continue;
    const float s_a = sa[m];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int n = n0 + (j < 4 ? tx * 4 + j : kBN / 2 + tx * 4 + (j - 4));
      if (n < N) C[(size_t)m * N + n] = __float2half_rn(accf[i][j] * s_a);
    }
  }
}

template <int MT, int NG, int CPG, int TB>
void launch_gemv_cpg(const int4* A, const int4* Wt, const int* S,
                     const unsigned* SOt, half* C, const float* sa, int M,
                     int N, int ntiles, int ngroups) {
  dim3 grid((ntiles + NG - 1) / NG, (M + MT - 1) / MT);
  gemv_tiled<MT, NG, CPG, TB>
      <<<grid, kWarps * 32, 0, c10::cuda::getCurrentCUDAStream()>>>(
          A, Wt, S, SOt, C, sa, M, N, ntiles, ngroups);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int MT, int NG, int TB>
void launch_gemv_tb(int cpg, const int4* A, const int4* Wt, const int* S,
                    const unsigned* SOt, half* C, const float* sa, int M, int N,
                    int ntiles, int ngroups) {
  switch (cpg) {
    case 1:
      launch_gemv_cpg<MT, NG, 1, 1>(A, Wt, S, SOt, C, sa, M, N, ntiles,
                                    ngroups);
      break;
    case 2:
      launch_gemv_cpg<MT, NG, 2, (TB > 2 ? 2 : TB)>(A, Wt, S, SOt, C, sa, M, N,
                                                    ntiles, ngroups);
      break;
    case 4:
      launch_gemv_cpg<MT, NG, 4, (TB > 4 ? 4 : TB)>(A, Wt, S, SOt, C, sa, M, N,
                                                    ntiles, ngroups);
      break;
    default:
      launch_gemv_cpg<MT, NG, 8, TB>(A, Wt, S, SOt, C, sa, M, N, ntiles,
                                     ngroups);
      break;
  }
}

template <int MT, int NG, int CPG>
void launch_gemv_smem_cpg(const int4* A, const int4* Wt, const int* S,
                          const unsigned* SOt, half* C, const float* sa, int M,
                          int N, int ntiles, int ngroups) {
  dim3 grid((ntiles + NG - 1) / NG, (M + MT - 1) / MT);
  gemv_smem<MT, NG, CPG>
      <<<grid, kWarps * 32, 0, c10::cuda::getCurrentCUDAStream()>>>(
          A, Wt, S, SOt, C, sa, M, N, ntiles, ngroups);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int MT, int NG>
void launch_gemv_smem(int cpg, const int4* A, const int4* Wt, const int* S,
                      const unsigned* SOt, half* C, const float* sa, int M,
                      int N, int ntiles, int ngroups) {
  switch (cpg) {
    case 1:
      launch_gemv_smem_cpg<MT, NG, 1>(A, Wt, S, SOt, C, sa, M, N, ntiles,
                                      ngroups);
      break;
    case 2:
      launch_gemv_smem_cpg<MT, NG, 2>(A, Wt, S, SOt, C, sa, M, N, ntiles,
                                      ngroups);
      break;
    case 4:
      launch_gemv_smem_cpg<MT, NG, 4>(A, Wt, S, SOt, C, sa, M, N, ntiles,
                                      ngroups);
      break;
    default:
      launch_gemv_smem_cpg<MT, NG, 8>(A, Wt, S, SOt, C, sa, M, N, ntiles,
                                      ngroups);
      break;
  }
}

template <typename scalar_t, int MT, int NG, int GS>
void launch_gemv_f32_gs(const scalar_t* X, const int4* Wt, const unsigned* SOt,
                        scalar_t* C, int M, int N, int K, int ntiles,
                        int ngroups) {
  dim3 grid((ntiles + NG - 1) / NG, (M + MT - 1) / MT);
  gemv_f32<scalar_t, MT, NG, GS>
      <<<grid, kWarps * 32, 0, c10::cuda::getCurrentCUDAStream()>>>(
          X, Wt, SOt, C, M, N, K, ntiles, ngroups);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t, int MT, int NG>
void launch_gemv_f32(int group_size, const scalar_t* X, const int4* Wt,
                     const unsigned* SOt, scalar_t* C, int M, int N, int K,
                     int ntiles, int ngroups) {
  switch (group_size) {
    case 32:
      launch_gemv_f32_gs<scalar_t, MT, NG, 32>(X, Wt, SOt, C, M, N, K, ntiles,
                                               ngroups);
      break;
    case 64:
      launch_gemv_f32_gs<scalar_t, MT, NG, 64>(X, Wt, SOt, C, M, N, K, ntiles,
                                               ngroups);
      break;
    case 128:
      launch_gemv_f32_gs<scalar_t, MT, NG, 128>(X, Wt, SOt, C, M, N, K, ntiles,
                                                ngroups);
      break;
    default:
      launch_gemv_f32_gs<scalar_t, MT, NG, 256>(X, Wt, SOt, C, M, N, K, ntiles,
                                                ngroups);
      break;
  }
}

template <typename scalar_t>
void launch_gemv_f32_tokens(int group_size, const scalar_t* X, const int4* Wt,
                            const unsigned* SOt, scalar_t* C, int M, int N,
                            int K, int ntiles, int ngroups) {
#define F32(MT_)                                                        \
  launch_gemv_f32<scalar_t, MT_, 2>(group_size, X, Wt, SOt, C, M, N, K, \
                                    ntiles, ngroups)
  if (M <= 1)
    F32(1);
  else if (M <= 2)
    F32(2);
  else if (M <= 4)
    F32(4);
  else
    F32(8);
#undef F32
}

template <int GW, int BM>
void launch_tile(const int4* A, const int4* W, const int* S32,
                 const unsigned* SO, half* C, const float* sa, int M, int N,
                 int KC, int ngroups) {
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const int rows = (M + BM - 1) / BM;
  if constexpr (GW == 64) {
    const auto* prop = at::cuda::getCurrentDeviceProperties();
    if (prop->major == 6 && prop->minor == 1) {
      // More CTAs reduce the final partial wave on narrower projections.
      gemm_tile<GW, BM, 64><<<dim3((N + 63) / 64, rows), 128, 0, stream>>>(
          A, W, S32, SO, C, sa, M, N, KC, ngroups);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
  }
  gemm_tile<GW, BM, 128><<<dim3((N + 127) / 128, rows), 256, 0, stream>>>(
      A, W, S32, SO, C, sa, M, N, KC, ngroups);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int BM>
void launch_tile_group(int group_size, const int4* A, const int4* W,
                       const int* S32, const unsigned* SO, half* C,
                       const float* sa, int M, int N, int KC, int ngroups) {
  switch (group_size) {
    case 32:
      launch_tile<8, BM>(A, W, S32, SO, C, sa, M, N, KC, ngroups);
      break;
    case 64:
      launch_tile<16, BM>(A, W, S32, SO, C, sa, M, N, KC, ngroups);
      break;
    case 128:
      launch_tile<32, BM>(A, W, S32, SO, C, sa, M, N, KC, ngroups);
      break;
    case 256:
      launch_tile<64, BM>(A, W, S32, SO, C, sa, M, N, KC, ngroups);
      break;
    default:
      TORCH_CHECK(false,
                  "tile kernel supports group sizes 32, 64, 128 and 256");
  }
}

}  // namespace

std::vector<torch::Tensor> quant_act(torch::Tensor x, int64_t group_size) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2,
              "x must be a contiguous 2-D CUDA tensor");
  const int64_t M = x.size(0), K = x.size(1);
  TORCH_CHECK(group_size >= kChunk && group_size <= 256 &&
                  (group_size & (group_size - 1)) == 0 && K % group_size == 0,
              "group_size must be 32, 64, 128 or 256 and divide K");
  const c10::cuda::CUDAGuard device_guard(x.device());
  auto q = torch::empty({M, K}, x.options().dtype(torch::kInt8));
  auto scale = torch::empty({M}, x.options().dtype(torch::kFloat32));
  auto sums =
      torch::empty({M, K / group_size}, x.options().dtype(torch::kInt32));
  if (M == 0) return {q, scale, sums};
  if (x.scalar_type() == at::kHalf && K % 8 == 0 && K <= 8 * 256 * 12) {
    const int nv = (K / 8 + 255) / 256;
    const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
#define QUANT_FP16(NV_)                                      \
  quant_act_fp16_kernel<NV_>                                 \
      <<<M, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(    \
          xp, q.data_ptr<int8_t>(), scale.data_ptr<float>(), \
          sums.data_ptr<int>(), (int)K, (int)(group_size / 8))
    switch (nv) {
      case 1:
        QUANT_FP16(1);
        break;
      case 2:
        QUANT_FP16(2);
        break;
      case 3:
        QUANT_FP16(3);
        break;
      case 4:
        QUANT_FP16(4);
        break;
      case 5:
        QUANT_FP16(5);
        break;
      case 6:
        QUANT_FP16(6);
        break;
      case 7:
        QUANT_FP16(7);
        break;
      case 8:
        QUANT_FP16(8);
        break;
      case 9:
        QUANT_FP16(9);
        break;
      case 10:
        QUANT_FP16(10);
        break;
      case 11:
        QUANT_FP16(11);
        break;
      default:
        QUANT_FP16(12);
        break;
    }
#undef QUANT_FP16
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q, scale, sums};
  }
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, x.scalar_type(), "quant_act", [&] {
        quant_act_kernel<scalar_t>
            <<<M, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
                x.data_ptr<scalar_t>(), q.data_ptr<int8_t>(),
                scale.data_ptr<float>(), sums.data_ptr<int>(), (int)K,
                (int)(group_size / 8));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q, scale, sums};
}

// Interleaves checkpoint-layout weights for the kernels below.
//   w:  uint8 [N, K/2] packed codes   ->  uint8 [N/32 (padded), K/32, 32, 16]
//   so: int32 [N, K/G] (scale, offset) ->  int32 [N/32 (padded), K/G, 32]
std::vector<torch::Tensor> w4a8_pack(torch::Tensor w, torch::Tensor so) {
  TORCH_CHECK(w.is_contiguous() && so.is_contiguous() && w.dim() == 2 &&
              so.dim() == 2 && w.size(0) == so.size(0));
  const int64_t N = w.size(0), KB = w.size(1), G = so.size(1);
  TORCH_CHECK(KB % 16 == 0, "K must be a multiple of 32");
  const int64_t ntiles = (N + 31) / 32, KC = KB / 16;
  auto wt = torch::zeros({ntiles, KC, 32, 16}, w.options());
  auto sot = torch::zeros({ntiles, G, 32}, so.options());
  using torch::indexing::Slice;
  auto wpad = torch::zeros({ntiles * 32, KB}, w.options());
  wpad.slice(0, 0, N).copy_(w);
  wt.copy_(wpad.view({ntiles, 32, KC, 16}).permute({0, 2, 1, 3}));
  auto spad = torch::zeros({ntiles * 32, G}, so.options());
  spad.slice(0, 0, N).copy_(so);
  sot.copy_(spad.view({ntiles, 32, G}).permute({0, 2, 1}));
  return {wt, sot};
}

// q/scale/sums come from quant_act; wt/sot from w4a8_pack; n is the true number
// of output rows.
torch::Tensor w4a8_gemm(torch::Tensor q, torch::Tensor sa, torch::Tensor sums,
                        torch::Tensor wt, torch::Tensor sot, int64_t n,
                        int64_t group_size) {
  TORCH_CHECK(q.is_cuda() && wt.is_cuda() && sot.is_cuda() && sa.is_cuda() &&
              sums.is_cuda());
  TORCH_CHECK(q.scalar_type() == torch::kInt8 &&
              wt.scalar_type() == torch::kUInt8);
  TORCH_CHECK(sot.scalar_type() == torch::kInt32 &&
              sa.scalar_type() == torch::kFloat32 &&
              sums.scalar_type() == torch::kInt32);
  TORCH_CHECK(q.is_contiguous() && wt.is_contiguous() && sot.is_contiguous() &&
              sa.is_contiguous() && sums.is_contiguous());
  const int M = q.size(0), K = q.size(1), N = n;
  TORCH_CHECK(
      K % kChunk == 0 && group_size % kChunk == 0 && K % group_size == 0,
      "K and group_size must be multiples of 32 and K % group_size == 0");
  TORCH_CHECK((group_size & (group_size - 1)) == 0,
              "group_size must be a power of two");
  const int ngroups = K / group_size;
  const int KC = K / kChunk;
  const int ntiles = (N + 31) / 32;
  TORCH_CHECK(wt.dim() == 4 && wt.size(0) == ntiles && wt.size(1) == KC,
              "weights must come from w4a8_pack for this K and N");
  TORCH_CHECK(
      sot.dim() == 3 && sot.size(0) == ntiles && sot.size(1) == ngroups &&
      sot.size(2) == 32,
      "scale/offset must come from w4a8_pack for this K and group size");
  TORCH_CHECK(
      sa.numel() == M && sums.size(0) == M && sums.size(1) == ngroups,
      "activation group sums must come from quant_act with this group_size");
  const c10::cuda::CUDAGuard device_guard(q.device());
  auto out = torch::empty({M, N}, q.options().dtype(torch::kFloat16));
  if (M == 0) return out;
  const int cpg = group_size / kChunk;
  const int4* A = reinterpret_cast<const int4*>(q.data_ptr<int8_t>());
  const int4* W = reinterpret_cast<const int4*>(wt.data_ptr<uint8_t>());
  const int* S = sums.data_ptr<int>();
  // Contiguous slices with a storage offset may lack uint4 alignment.
  if (M > 16 && reinterpret_cast<uintptr_t>(sot.data_ptr()) % 16 != 0)
    sot = sot.clone();
  const unsigned* SO = reinterpret_cast<const unsigned*>(sot.data_ptr<int>());
  half* C = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  const float* SA = sa.data_ptr<float>();

#define GEMV(MT_, NG_, TB_) \
  launch_gemv_tb<MT_, NG_, TB_>(cpg, A, W, S, SO, C, SA, M, N, ntiles, ngroups)
#define GEMV_SMEM(MT_, NG_) \
  launch_gemv_smem<MT_, NG_>(cpg, A, W, S, SO, C, SA, M, N, ntiles, ngroups)
#define TILE(BM_) \
  launch_tile_group<BM_>(group_size, A, W, S, SO, C, SA, M, N, KC, ngroups)
  // Tilings chosen from sweeps on a P40 over the Muse Glimmer 1.5 layer shapes.
  if (M <= 1)
    GEMV(1, 2, 4);
  else if (M <= 2)
    GEMV(2, 2, 4);
  else if (M <= 4)
    GEMV(4, 4, 4);
  else if (M <= 8)
    GEMV_SMEM(8, 2);
  else if (M <= 16)
    GEMV_SMEM(16, 1);
  else {
    TORCH_CHECK(K % 64 == 0, "the tile kernel needs K % 64 == 0");
    if (M <= 32)
      TILE(32);
    else
      TILE(64);
  }
#undef GEMV
#undef GEMV_SMEM
#undef TILE
  return out;
}

// Weight-only GEMM: x [M, K] (fp16 / bf16 / fp32) times the interleaved
// weights, result in x's dtype.  Token blocks of at most 8 rows re-read the
// weights, so it is meant for small M.
torch::Tensor w4a16_gemv(torch::Tensor x, torch::Tensor wt, torch::Tensor sot,
                         int64_t n, int64_t group_size) {
  TORCH_CHECK(x.is_cuda() && wt.is_cuda() && sot.is_cuda());
  TORCH_CHECK(x.is_contiguous() && x.dim() == 2, "x must be contiguous [M, K]");
  TORCH_CHECK(wt.scalar_type() == torch::kUInt8 &&
              sot.scalar_type() == torch::kInt32);
  TORCH_CHECK(wt.is_contiguous() && sot.is_contiguous());
  const int M = x.size(0), K = x.size(1), N = n;
  TORCH_CHECK(group_size >= kChunk && group_size <= 256 &&
                  (group_size & (group_size - 1)) == 0 && K % group_size == 0,
              "group_size must be 32, 64, 128 or 256 and divide K");
  const int ngroups = K / group_size;
  const int ntiles = (N + 31) / 32;
  TORCH_CHECK(wt.dim() == 4 && wt.size(0) == ntiles &&
                  wt.size(1) == K / kChunk && sot.dim() == 3 &&
                  sot.size(0) == ntiles && sot.size(1) == ngroups,
              "weights must come from w4a8_pack for this K, N and group size");
  const c10::cuda::CUDAGuard device_guard(x.device());
  auto out = torch::empty({M, N}, x.options());
  if (M == 0) return out;
  const int4* W = reinterpret_cast<const int4*>(wt.data_ptr<uint8_t>());
  const unsigned* SO = reinterpret_cast<const unsigned*>(sot.data_ptr<int>());
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, x.scalar_type(), "w4a16_gemv", [&] {
        launch_gemv_f32_tokens<scalar_t>(group_size, x.data_ptr<scalar_t>(), W,
                                         SO, out.data_ptr<scalar_t>(), M, N, K,
                                         ntiles, ngroups);
      });
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("w4a16_gemv", &w4a16_gemv,
        "weight-only fp32-FMA GEMV over interleaved tiles");
  m.def("quant_act", &quant_act, "dynamic per-token int8 quantization");
  m.def("w4a8_pack", &w4a8_pack, "interleave weights into 32-row tiles");
  m.def("w4a8_gemm", &w4a8_gemm, "affine W4 x int8 DP4A GEMM");
}

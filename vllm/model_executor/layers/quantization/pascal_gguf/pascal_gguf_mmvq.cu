// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Portions adapted from ggml (https://github.com/ggml-org/ggml), Copyright (c)
// 2023-2026 The ggml authors, MIT License; see NOTICE.

// A2 prototype: direct quantized expert GEMV on compact GGUF blocks (sm_61
// DP4A), no expanded weights.
//
// Arithmetic follows ggml's mmvq (ggml/src/ggml-cuda/vecdotq.cuh:
// vec_dot_{q8_0,iq4_nl,iq4_xs,iq3_s}_q8_1, mmvq.cu: mul_mat_vec_q_moe): int8
// weight codes x int8 activations accumulated in int32 with
// __dp4a per 32-value group, integer sub-block scale applied to the int32 sum,
// then fp16 d * activation scale in fp32. Copyright (c) 2023-2026 The ggml
// authors, MIT License (format definitions, kvalues_iq4nl, the IQ3_S grid and
// the dot-product structure are theirs).
//
// Activations are quantized per 32 values (absmax/127, round-to-nearest) =
// ggml's block_q8_1 d.
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

namespace {
constexpr int NT_MAX = 8;
__constant__ __align__(16) int8_t kv[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ float h2f(const uint8_t* p) {  // 2-byte aligned fp16
  return __half2float(
      __ushort_as_half(*reinterpret_cast<const unsigned short*>(p)));
}
__device__ __forceinline__ int ld32(
    const uint8_t* p) {  // 2-byte aligned load of 4 bytes (two 16-bit loads)
  const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
  return (int)((unsigned)q[0] | ((unsigned)q[1] << 16));
}
// 4 table lookups of nibbles packed in 'q4' (low nibbles -> .x, high nibbles ->
// .y), as 4 int8 per int. D3-4: byte-permute lookup (ggml's
// get_int_from_table_16, ggml/src/ggml-cuda/vecdotq.cuh, MIT): the table is
// read as four uniform 32-bit constant words (one broadcast each) instead of 8
// lane-divergent constant byte loads per call, which serialized. Same table,
// same output bytes.
__device__ __forceinline__ int2 tab16(int q4_) {
  const uint32_t q4 = (uint32_t)q4_;
  const uint32_t* t32 = reinterpret_cast<const uint32_t*>(kv);
  uint32_t tmp[2];
  const uint32_t sel_hi = 0x32103210u | ((q4 & 0x88888888u) >> 1);
#pragma unroll
  for (uint32_t i = 0; i < 2; ++i) {
    const uint32_t sh = 16 * i;
    const uint32_t lo = __byte_perm(t32[0], t32[1], q4 >> sh);
    const uint32_t hi = __byte_perm(t32[2], t32[3], q4 >> sh);
    tmp[i] = __byte_perm(lo, hi, sel_hi >> sh);
  }
  return make_int2((int)__byte_perm(tmp[0], tmp[1], 0x6420),
                   (int)__byte_perm(tmp[0], tmp[1], 0x7531));
}

// Weight group (32 values) -> 8 int32 words of int8 codes (value order =
// reference order) and the fp32 scale. Q8_0
__device__ __forceinline__ float group_q8_0(const uint8_t* blk, int* w) {
#pragma unroll
  for (int i = 0; i < 8; i++) w[i] = ld32(blk + 2 + 4 * i);
  return h2f(blk);
}
// IQ4_NL: values 0..15 = low nibbles of qs[0..15], 16..31 = high nibbles
__device__ __forceinline__ float group_iq4_nl(const uint8_t* blk, int* w) {
#pragma unroll
  for (int i = 0; i < 4; i++) {
    int2 t = tab16(ld32(blk + 2 + 4 * i));
    w[i] = t.x;
    w[4 + i] = t.y;
  }
  return h2f(blk);
}
// IQ4_XS super-block sb (0..7)
__device__ __forceinline__ float group_iq4_xs(const uint8_t* blk, int sb,
                                              int* w) {
  const unsigned sh16 = (unsigned)blk[2] | ((unsigned)blk[3] << 8);
  const int ls = ((blk[4 + (sb >> 1)] >> (4 * (sb & 1))) & 15) |
                 (((sh16 >> (2 * sb)) & 3) << 4);
  const uint8_t* qs = blk + 8 + sb * 16;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    int2 t = tab16(ld32(qs + 4 * i));
    w[i] = t.x;
    w[4 + i] = t.y;
  }
  return h2f(blk) * (float)(ls - 32);
}
// IQ3_S sub-block sb (0..7): 8 grid entries of 4 odd values with signs
__device__ __forceinline__ float group_iq3_s(const uint8_t* blk, int sb,
                                             const uint32_t* grid, int* w) {
  const int s4 = (blk[106 + (sb >> 1)] >> (4 * (sb & 1))) & 15;
  // D3-7: the group's 8 qs bytes and 4 sign bytes as 16-bit loads (2-byte
  // aligned), same values as the byte reads
  const uint16_t* qs16 = reinterpret_cast<const uint16_t*>(blk + 2 + sb * 8);
  const uint16_t* sg16 = reinterpret_cast<const uint16_t*>(blk + 74 + sb * 4);
  const unsigned qsw[4] = {qs16[0], qs16[1], qs16[2], qs16[3]};
  const unsigned sgw[2] = {sg16[0], sg16[1]};
  const int qh = blk[66 + sb];
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int en = sb * 8 + j;
    const int idx = (int)((qsw[j >> 1] >> (8 * (j & 1))) & 255) |
                    (((qh >> (en & 7)) & 1) << 8);
    const int sg = (int)((sgw[j >> 2] >> (4 * (j & 3))) & 15);
    const int m = __vcmpne4(((sg & 1) << 7) | ((sg & 2) << 14) |
                                ((sg & 4) << 21) | ((sg & 8) << 28),
                            0);
    w[j] = __vsub4(((int)grid[idx]) ^ m, m);
  }
  return h2f(blk) * (float)(1 + 2 * s4);
}
// IQ3_XXS sub-block sb (0..7), block = fp16 d | 64 grid indices | 8 u32. Eight
// grid entries of 4 magnitudes; each consecutive pair of entries (8 values)
// takes 7 sign bits from the sub-block's u32, the 8th sign being their parity;
// the u32's top 4 bits are the scale. Same signed int8 values and scale d *
// (0.5 + n) * 0.5 as ggml's reference decoder (dequantize_row_iq3_xxs;
// iq3xxs_grid and the sign coding are theirs, MIT). Loads are 16-bit (2-byte
// aligned).
__device__ __forceinline__ float group_iq3_xxs(const uint8_t* blk, int sb,
                                               const uint32_t* grid, int* w) {
  const uint16_t* qs16 = reinterpret_cast<const uint16_t*>(blk + 2 + sb * 8);
  const unsigned qsw[4] = {qs16[0], qs16[1], qs16[2], qs16[3]};
  const uint32_t aux = (uint32_t)ld32(blk + 66 + sb * 4);
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int idx = (int)((qsw[j >> 1] >> (8 * (j & 1))) & 255);
    const uint32_t s7 = (aux >> (7 * (j >> 1))) & 127u;
    const uint32_t s8 = s7 | ((__popc(s7) & 1u) << 7);
    const unsigned sg = (j & 1) ? (s8 >> 4) : (s8 & 15u);
    const int m = __vcmpne4(((sg & 1) << 7) | ((sg & 2) << 14) |
                                ((sg & 4) << 21) | ((sg & 8) << 28),
                            0);
    w[j] = __vsub4(((int)grid[idx]) ^ m, m);
  }
  return h2f(blk) * (0.5f + (float)(aux >> 28)) * 0.5f;
}

template <int QT>
__device__ __forceinline__ void load_group(const uint8_t* rowp, int g,
                                           const uint32_t* grid, int* w,
                                           float& sc) {
  static_assert(QT >= 0 && QT <= 4, "unsupported qtype");
  if (QT == 0)
    sc = group_q8_0(rowp + (long long)g * 34, w);
  else if (QT == 1)
    sc = group_iq4_nl(rowp + (long long)g * 18, w);
  else if (QT == 2)
    sc = group_iq4_xs(rowp + (long long)(g >> 3) * 136, g & 7, w);
  else if (QT == 3)
    sc = group_iq3_s(rowp + (long long)(g >> 3) * 110, g & 7, grid, w);
  else
    sc = group_iq3_xxs(rowp + (long long)(g >> 3) * 98, g & 7, grid, w);
}
// Block geometry of every qtype: 0 Q8_0, 1 IQ4_NL, 2 IQ4_XS, 3 IQ3_S, 4
// IQ3_XXS, 5 Q4_0, 6 Q5_0, 7 Q4_1, 8 Q5_1, 9 Q4_K, 10 Q5_K, 11 Q6_K.
__host__ __device__ constexpr int qt_block(int qt) {
  return (qt == 0 || qt == 1 || (qt >= 5 && qt <= 8)) ? 32 : 256;
}
__host__ __device__ constexpr int qt_bytes(int qt) {
  return qt == 0    ? 34
         : qt == 1  ? 18
         : qt == 2  ? 136
         : qt == 3  ? 110
         : qt == 4  ? 98
         : qt == 5  ? 18
         : qt == 6  ? 22
         : qt == 7  ? 20
         : qt == 8  ? 24
         : qt == 9  ? 144
         : qt == 10 ? 176
                    : 210;
}
template <int QT>
constexpr long long row_bytes(int k) {
  return (long long)(k / qt_block(QT)) * qt_bytes(QT);
}

// Formats 5..11 have no exact int8 x one-scale form per 32 values (an additive
// min, or two scales per group), so the fp32 kernels decode them straight to
// the fp32 values of ggml's reference dequantizer (dequantize_row_*,
// ggml-quants.c; block layouts from ggml-common.h, Copyright (c) 2023-2026 The
// ggml authors, MIT License), with the same operation order and no fused
// multiply-add (__fmul_rn / __fadd_rn / __fsub_rn), so each value equals
// quants.dequantize exactly.
__device__ __forceinline__ void k_scale_min(const uint8_t* q, int j, int& sc,
                                            int& m) {  // ggml get_scale_min_k4
  if (j < 4) {
    sc = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}
template <int QT>
__device__ __forceinline__ void decode_group_f32(const uint8_t* rowp, int g,
                                                 float* f) {
  static_assert(QT >= 5 && QT <= 11, "fp32-decoded qtypes are 5..11");
  if (QT == 5 || QT == 6) {  // Q4_0 / Q5_0: (code - 8 | 16) * d
    const uint8_t* b = rowp + (long long)g * qt_bytes(QT);
    const float d = h2f(b);
    const uint32_t qh = QT == 6 ? (uint32_t)ld32(b + 2) : 0u;
    const uint8_t* qs = b + (QT == 6 ? 6 : 2);
#pragma unroll
    for (int j = 0; j < 16; j++) {
      int x0 = qs[j] & 15, x1 = qs[j] >> 4;
      if (QT == 6) {
        x0 = (x0 | (((qh >> j) & 1) << 4)) - 16;
        x1 = (x1 | (((qh >> (j + 16)) & 1) << 4)) - 16;
      } else {
        x0 -= 8;
        x1 -= 8;
      }
      f[j] = __fmul_rn((float)x0, d);
      f[j + 16] = __fmul_rn((float)x1, d);
    }
  } else if (QT == 7 || QT == 8) {  // Q4_1 / Q5_1: code * d + m
    const uint8_t* b = rowp + (long long)g * qt_bytes(QT);
    const float d = h2f(b), m = h2f(b + 2);
    const uint32_t qh = QT == 8 ? (uint32_t)ld32(b + 4) : 0u;
    const uint8_t* qs = b + (QT == 8 ? 8 : 4);
#pragma unroll
    for (int j = 0; j < 16; j++) {
      int x0 = qs[j] & 15, x1 = qs[j] >> 4;
      if (QT == 8) {
        x0 |= ((qh >> j) & 1) << 4;
        x1 |= ((qh >> (j + 16)) & 1) << 4;
      }
      f[j] = __fadd_rn(__fmul_rn((float)x0, d), m);
      f[j + 16] = __fadd_rn(__fmul_rn((float)x1, d), m);
    }
  } else if (QT == 9 ||
             QT ==
                 10) {  // Q4_K / Q5_K sub-block sb: (d * sc) * code - dmin * m
    const int sb = g & 7;
    const uint8_t* b = rowp + (long long)(g >> 3) * qt_bytes(QT);
    int sc, mi;
    k_scale_min(b + 4, sb, sc, mi);
    const float d1 = __fmul_rn(h2f(b), (float)sc),
                m1 = __fmul_rn(h2f(b + 2), (float)mi);
    const uint8_t* qs = b + (QT == 10 ? 48 : 16) + (sb >> 1) * 32;
    const int sh = (sb & 1) * 4;
#pragma unroll
    for (int l = 0; l < 32; l++) {
      int q = (qs[l] >> sh) & 15;
      if (QT == 10) q |= ((b[16 + l] >> sb) & 1) << 4;
      f[l] = __fsub_rn(__fmul_rn(d1, (float)q), m1);
    }
  } else {  // Q6_K group t: (d * sc[16 values]) * (code - 32)
    const int t = g & 7, half = t >> 2, tt = t & 3;
    const uint8_t* b = rowp + (long long)(g >> 3) * 210;
    const uint8_t* ql = b + 64 * half + (tt & 1) * 32;
    const uint8_t* qh = b + 128 + 32 * half;
    const int8_t* scs =
        reinterpret_cast<const int8_t*>(b + 192 + 8 * half + 2 * tt);
    const float d = h2f(b + 208);
    const float s0 = __fmul_rn(d, (float)scs[0]),
                s1 = __fmul_rn(d, (float)scs[1]);
    const int lsh = (tt >> 1) * 4, hsh = 2 * tt;
#pragma unroll
    for (int l = 0; l < 32; l++) {
      const int q = (((ql[l] >> lsh) & 15) | (((qh[l] >> hsh) & 3) << 4)) - 32;
      f[l] = __fmul_rn(l < 16 ? s0 : s1, (float)q);
    }
  }
}
// The 32 values of group g as fp32 factors and the group scale: value = factor
// * scale. Formats 0..4 return their int8 codes (load_group, unchanged) and the
// scale; formats 5..11 return the decoded values and scale 1 (exact).
template <int QT>
__device__ __forceinline__ float group_f32(const uint8_t* rowp, int g,
                                           const uint32_t* grid, float* f) {
  if constexpr (QT <= 4) {
    int w[8];
    float sc;
    load_group<QT>(rowp, g, grid, w, sc);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      f[4 * i] = (float)(int8_t)(w[i]);
      f[4 * i + 1] = (float)(int8_t)(w[i] >> 8);
      f[4 * i + 2] = (float)(int8_t)(w[i] >> 16);
      f[4 * i + 3] = (float)(int8_t)(w[i] >> 24);
    }
    return sc;
  } else {
    decode_group_f32<QT>(rowp, g, f);
    return 1.f;
  }
}

// SiTU-GLU of the two fused projections (gate g, up u), as vLLM's SituAndMul:
// beta * tanh(g / beta) * sigmoid(g) times linear_beta * tanh(u / linear_beta)
// (u unchanged when linear_beta <= 0). One definition for every MMVQ kernel.
__device__ __forceinline__ float situ_pair(float g, float u, float beta,
                                           float linear_beta) {
  const float gate = beta * tanhf(g / beta) * (1.f / (1.f + expf(-g)));
  const float up = linear_beta > 0.f ? linear_beta * tanhf(u / linear_beta) : u;
  return gate * up;
}
// The grid buffer holds the IQ3_S table (512 words) followed by the IQ3_XXS
// table (256 words).
constexpr int IQ3XXS_GRID_OFFSET = 512;

// x_q: int8 [T, K], x_d: float [T, K/32]. Block = 4 warps; warp = one output
// row; lanes stride over 32-groups. For each staged expert e (blockIdx.y)
// tokens [tok_start[e], tok_start[e+1]) are processed, NT at a time.
template <int QT, int NT, bool FUSED_SWIGLU, int ACT = 0>
__global__ void __launch_bounds__(128)
    mmvq_kernel(const uint8_t* __restrict__ raw, long long expert_stride,
                long long off_a, long long off_b,
                const int8_t* __restrict__ x_q, const float* __restrict__ x_d,
                int k, int nrows, const int* __restrict__ tok_idx,
                const int* __restrict__ tok_start, float* __restrict__ y,
                const uint32_t* __restrict__ grid_g,
                const int* __restrict__ slots) {
  static_assert(ACT == 0, "the int8-activation kernel implements SwiGLU only");
  __shared__ uint32_t grid_s[512];
  if (QT == 3) {
    for (int i = threadIdx.x; i < 512; i += 128) grid_s[i] = grid_g[i];
    __syncthreads();
  }
  if (QT == 4) {
    for (int i = threadIdx.x; i < 256; i += 128)
      grid_s[i] = grid_g[IQ3XXS_GRID_OFFSET + i];
    __syncthreads();
  }
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp;
  if (row >= nrows) return;
  const int e = blockIdx.y;
  const int t0 = tok_start[e], t1 = tok_start[e + 1];
  const long long src = slots ? (long long)slots[e]
                              : (long long)e;  // cache slot of staged expert e
  const uint8_t* wa =
      raw + src * expert_stride + off_a + (long long)row * row_bytes<QT>(k);
  const uint8_t* wb =
      raw + src * expert_stride + off_b + (long long)row * row_bytes<QT>(k);
  const int ngroups = k / 32;
  for (int tb = t0; tb < t1; tb += NT) {
    const int nt = min(NT, t1 - tb);
    float acc_a[NT], acc_b[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
      acc_a[j] = 0.f;
      acc_b[j] = 0.f;
    }
    for (int g = lane; g < ngroups; g += 32) {
      int w[8];
      float sc;
      load_group<QT>(wa, g, grid_s, w, sc);
      int wb_[8];
      float sc2 = 0.f;
      if (FUSED_SWIGLU) load_group<QT>(wb, g, grid_s, wb_, sc2);
#pragma unroll
      for (int j = 0; j < NT; j++) {
        if (j < nt) {
          const int t = tok_idx[tb + j];
          const int* xq =
              reinterpret_cast<const int*>(x_q + (long long)t * k + g * 32);
          const float xd = x_d[(long long)t * ngroups + g];
          int s = 0;
#pragma unroll
          for (int i = 0; i < 8; i++) s = __dp4a(w[i], xq[i], s);
          acc_a[j] += xd * sc * (float)s;
          if (FUSED_SWIGLU) {
            int s2 = 0;
#pragma unroll
            for (int i = 0; i < 8; i++) s2 = __dp4a(wb_[i], xq[i], s2);
            acc_b[j] += xd * sc2 * (float)s2;
          }
        }
      }
    }
#pragma unroll
    for (int j = 0; j < NT; j++) {
      float a = acc_a[j], b = acc_b[j];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, o);
        b += __shfl_xor_sync(0xffffffffu, b, o);
      }
      if (lane == 0 && j < nt) {
        const int slot =
            tb + j;  // y is indexed by the (sorted) token-slot position
        y[(long long)slot * nrows + row] =
            FUSED_SWIGLU ? (a / (1.f + __expf(-a))) * b : a;
      }
    }
  }
}

// A3: fp32 activations x int8 weight codes (decoded in registers), fp32 FMA.
// Same grouping, same scales and same epilogue structure as mmvq_kernel, but no
// activation quantization: numerically equal to the fp32 reference up to fp32
// summation order (the weight side is exact). Used when expert activations must
// not be quantized.
template <int QT, int NT, bool FUSED_SWIGLU, int ACT = 0>
__global__ void __launch_bounds__(128)
    mmvq_f32_kernel(const uint8_t* __restrict__ raw, long long expert_stride,
                    long long off_a, long long off_b,
                    const float* __restrict__ x, int k, int nrows,
                    const int* __restrict__ tok_idx,
                    const int* __restrict__ tok_start, float* __restrict__ y,
                    const uint32_t* __restrict__ grid_g,
                    const int* __restrict__ slots, float act_beta,
                    float act_linear_beta) {
  __shared__ uint32_t grid_s[512];
  if (QT == 3) {
    for (int i = threadIdx.x; i < 512; i += 128) grid_s[i] = grid_g[i];
    __syncthreads();
  }
  if (QT == 4) {
    for (int i = threadIdx.x; i < 256; i += 128)
      grid_s[i] = grid_g[IQ3XXS_GRID_OFFSET + i];
    __syncthreads();
  }
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp;
  if (row >= nrows) return;
  const int e = blockIdx.y;
  const int t0 = tok_start[e], t1 = tok_start[e + 1];
  const long long src = slots ? (long long)slots[e] : (long long)e;
  const uint8_t* wa =
      raw + src * expert_stride + off_a + (long long)row * row_bytes<QT>(k);
  const uint8_t* wb =
      raw + src * expert_stride + off_b + (long long)row * row_bytes<QT>(k);
  const int ngroups = k / 32;
  for (int tb = t0; tb < t1; tb += NT) {
    const int nt = min(NT, t1 - tb);
    float acc_a[NT], acc_b[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
      acc_a[j] = 0.f;
      acc_b[j] = 0.f;
    }
    for (int g = lane; g < ngroups; g += 32) {
      float fa[32], fb[32];
      const float sc = group_f32<QT>(wa, g, grid_s, fa);
      float sc2 = 0.f;
      if (FUSED_SWIGLU) sc2 = group_f32<QT>(wb, g, grid_s, fb);
#pragma unroll
      for (int j = 0; j < NT; j++) {
        if (j < nt) {
          const int t = tok_idx[tb + j];
          const float4* xr =
              reinterpret_cast<const float4*>(x + (long long)t * k + g * 32);
          float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, b0 = 0.f, b1 = 0.f,
                b2 = 0.f, b3 = 0.f;
#pragma unroll
          for (int i = 0; i < 8; i++) {
            const float4 v = xr[i];
            a0 = fmaf(v.x, fa[4 * i], a0);
            a1 = fmaf(v.y, fa[4 * i + 1], a1);
            a2 = fmaf(v.z, fa[4 * i + 2], a2);
            a3 = fmaf(v.w, fa[4 * i + 3], a3);
            if (FUSED_SWIGLU) {
              b0 = fmaf(v.x, fb[4 * i], b0);
              b1 = fmaf(v.y, fb[4 * i + 1], b1);
              b2 = fmaf(v.z, fb[4 * i + 2], b2);
              b3 = fmaf(v.w, fb[4 * i + 3], b3);
            }
          }
          acc_a[j] += sc * ((a0 + a1) + (a2 + a3));
          if (FUSED_SWIGLU) acc_b[j] += sc2 * ((b0 + b1) + (b2 + b3));
        }
      }
    }
#pragma unroll
    for (int j = 0; j < NT; j++) {
      float a = acc_a[j], b = acc_b[j];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, o);
        b += __shfl_xor_sync(0xffffffffu, b, o);
      }
      if (lane == 0 && j < nt) {
        const int slot = tb + j;
        y[(long long)slot * nrows + row] =
            FUSED_SWIGLU
                ? (ACT == 1 ? situ_pair(a, b, act_beta, act_linear_beta)
                            : (a / (1.f + expf(-a))) * b)
                : a;
      }
    }
  }
}

// K-quant decode (Q4_K, Q5_K, Q6_K) with vector loads: the same fp32 values as
// decode_group_f32 (same expressions, same rounding), but a group's bytes are
// read as 16-byte words (Q4_K / Q5_K blocks are 144 / 176 bytes, multiples of
// 16, so a 16-byte-aligned row keeps every block aligned) or as aligned 32-bit
// words joined by funnel shifts (Q6_K blocks are 210 bytes: 2-byte aligned),
// instead of one byte load per value. The byte loads made the decode kernel
// load-issue bound (Q5_K K=512 experts ran at ~70 GB/s on a P40).
__device__ __forceinline__ float h2f_bits(uint32_t bits) {
  return __half2float(__ushort_as_half((unsigned short)bits));
}
__device__ __forceinline__ uint32_t byte_of(const uint32_t* w, int i) {
  return (w[i >> 2] >> (8 * (i & 3))) & 0xFFu;
}
// 32 bytes from a 2-byte-aligned address as 8 words (little-endian), via 9
// aligned 32-bit loads; the 9th word lies inside the same K-quant block for
// every call site.
__device__ __forceinline__ void ld32b_a2(const uint8_t* p, uint32_t* w) {
  const uintptr_t a = reinterpret_cast<uintptr_t>(p);
  const uint32_t* q = reinterpret_cast<const uint32_t*>(a & ~(uintptr_t)3);
  const uint32_t sh = (uint32_t)(a & 3) * 8;
  uint32_t v[9];
#pragma unroll
  for (int i = 0; i < 9; i++) v[i] = q[i];
#pragma unroll
  for (int i = 0; i < 8; i++) w[i] = __funnelshift_r(v[i], v[i + 1], sh);
}
__device__ __forceinline__ void ld32b_a16(const uint8_t* p, uint32_t* w) {
  const uint4 a = reinterpret_cast<const uint4*>(p)[0];
  const uint4 b = reinterpret_cast<const uint4*>(p)[1];
  w[0] = a.x;
  w[1] = a.y;
  w[2] = a.z;
  w[3] = a.w;
  w[4] = b.x;
  w[5] = b.y;
  w[6] = b.z;
  w[7] = b.w;
}
template <int QT>
__device__ __forceinline__ void decode_group_f32_vec(const uint8_t* rowp, int g,
                                                     float* f) {
  static_assert(QT >= 9 && QT <= 11, "vector decode covers Q4_K, Q5_K, Q6_K");
  if constexpr (QT == 9 || QT == 10) {
    const int sb = g & 7;
    const uint8_t* b = rowp + (long long)(g >> 3) * qt_bytes(QT);
    const uint32_t dm = *reinterpret_cast<const uint32_t*>(b);
    uint32_t s[3];
#pragma unroll
    for (int i = 0; i < 3; i++)
      s[i] = reinterpret_cast<const uint32_t*>(b + 4)[i];
    int sc, mi;  // ggml get_scale_min_k4 on the 12 scale bytes
    if (sb < 4) {
      sc = (int)(byte_of(s, sb) & 63);
      mi = (int)(byte_of(s, sb + 4) & 63);
    } else {
      sc = (int)((byte_of(s, sb + 4) & 0xF) | ((byte_of(s, sb - 4) >> 6) << 4));
      mi = (int)((byte_of(s, sb + 4) >> 4) | ((byte_of(s, sb) >> 6) << 4));
    }
    const float d1 = __fmul_rn(h2f_bits(dm & 0xFFFFu), (float)sc),
                m1 = __fmul_rn(h2f_bits(dm >> 16), (float)mi);
    uint32_t qs[8];
    ld32b_a16(b + (QT == 10 ? 48 : 16) + (sb >> 1) * 32, qs);
    uint32_t qh[8];
    if (QT == 10) ld32b_a16(b + 16, qh);
    const int sh = (sb & 1) * 4;
#pragma unroll
    for (int l = 0; l < 32; l++) {
      int q = (int)((byte_of(qs, l) >> sh) & 15);
      if (QT == 10) q |= (int)((byte_of(qh, l) >> sb) & 1) << 4;
      f[l] = __fsub_rn(__fmul_rn(d1, (float)q), m1);
    }
  } else {  // Q6_K group t: (d * sc[16 values]) * (code - 32)
    const int t = g & 7, half = t >> 2, tt = t & 3;
    const uint8_t* b = rowp + (long long)(g >> 3) * 210;
    uint32_t ql[8], qh[8];
    ld32b_a2(b + 64 * half + (tt & 1) * 32, ql);
    ld32b_a2(b + 128 + 32 * half, qh);
    const uint32_t scw =
        *reinterpret_cast<const unsigned short*>(b + 192 + 8 * half + 2 * tt);
    const float d = h2f(b + 208);
    const float s0 = __fmul_rn(d, (float)(int8_t)(scw & 0xFFu)),
                s1 = __fmul_rn(d, (float)(int8_t)(scw >> 8));
    const int lsh = (tt >> 1) * 4, hsh = 2 * tt;
#pragma unroll
    for (int l = 0; l < 32; l++) {
      const int q = (int)(((byte_of(ql, l) >> lsh) & 15) |
                          (((byte_of(qh, l) >> hsh) & 3) << 4)) -
                    32;
      f[l] = __fmul_rn(l < 16 ? s0 : s1, (float)q);
    }
  }
}

// Q6_K group g of a row held in shared memory: decode_group_f32_vec<11>'s
// expressions on byte reads.
__device__ __forceinline__ void q6k_group_smem(const uint8_t* rowp, int g,
                                               float* f) {
  const int t = g & 7, half = t >> 2, tt = t & 3;
  const uint8_t* b = rowp + (g >> 3) * 210;
  const uint8_t* ql = b + 64 * half + (tt & 1) * 32;
  const uint8_t* qh = b + 128 + 32 * half;
  const uint32_t scw = (uint32_t)b[192 + 8 * half + 2 * tt] |
                       ((uint32_t)b[193 + 8 * half + 2 * tt] << 8);
  const float d = h2f_bits((uint32_t)b[208] | ((uint32_t)b[209] << 8));
  const float s0 = __fmul_rn(d, (float)(int8_t)(scw & 0xFFu)),
              s1 = __fmul_rn(d, (float)(int8_t)(scw >> 8));
  const int lsh = (tt >> 1) * 4, hsh = 2 * tt;
#pragma unroll
  for (int l = 0; l < 32; l++) {
    const int q = (int)((((uint32_t)ql[l] >> lsh) & 15) |
                        ((((uint32_t)qh[l] >> hsh) & 3) << 4)) -
                  32;
    f[l] = __fmul_rn(l < 16 ? s0 : s1, (float)q);
  }
}
// mmvq_f32_kernel for K-quant experts (SwiGLU or unfused), bit-identical to it:
// lane l of a row handles groups l, l + LPR, ... with the same per-group fma
// chains and accumulation, and the same xor-shuffle reduction. LPR = 16 lanes
// per row when the row has at most 16 groups (K <= 512): two rows per warp
// instead of a half-idle warp; the reduction first adds the +0 the idle partner
// lane contributed in mmvq_f32_kernel (xor 16), so even the sign of a zero
// matches.
template <int QT, int NT, bool FUSED_SWIGLU, int LPR>
__global__ void __launch_bounds__(128)
    mmvq_f32_kq_kernel(const uint8_t* __restrict__ raw, long long expert_stride,
                       long long off_a, long long off_b,
                       const float* __restrict__ x, int k, int nrows,
                       const int* __restrict__ tok_idx,
                       const int* __restrict__ tok_start, float* __restrict__ y,
                       const int* __restrict__ slots) {
  static_assert(LPR == 32 || LPR == 16, "16 or 32 lanes per row");
  constexpr int RPW = 32 / LPR;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int l = lane % LPR;
  const int row = (blockIdx.x * 4 + warp) * RPW + lane / LPR;
  const bool valid = row < nrows;
  const int e = blockIdx.y;
  const int t0 = tok_start[e], t1 = tok_start[e + 1];
  const long long src = slots ? (long long)slots[e] : (long long)e;
  const int vrow = valid ? row : 0;
  const uint8_t* wa =
      raw + src * expert_stride + off_a + (long long)vrow * row_bytes<QT>(k);
  const uint8_t* wb =
      raw + src * expert_stride + off_b + (long long)vrow * row_bytes<QT>(k);
  const int ngroups = valid ? k / 32 : 0;
  for (int tb = t0; tb < t1; tb += NT) {
    const int nt = min(NT, t1 - tb);
    float acc_a[NT], acc_b[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
      acc_a[j] = 0.f;
      acc_b[j] = 0.f;
    }
    for (int g = l; g < ngroups; g += LPR) {
      float fa[32], fb[32];
      decode_group_f32_vec<QT>(wa, g, fa);
      if (FUSED_SWIGLU) decode_group_f32_vec<QT>(wb, g, fb);
#pragma unroll
      for (int j = 0; j < NT; j++) {
        if (j < nt) {
          const int t = tok_idx[tb + j];
          const float4* xr =
              reinterpret_cast<const float4*>(x + (long long)t * k + g * 32);
          float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, b0 = 0.f, b1 = 0.f,
                b2 = 0.f, b3 = 0.f;
#pragma unroll
          for (int i = 0; i < 8; i++) {
            const float4 v = xr[i];
            a0 = fmaf(v.x, fa[4 * i], a0);
            a1 = fmaf(v.y, fa[4 * i + 1], a1);
            a2 = fmaf(v.z, fa[4 * i + 2], a2);
            a3 = fmaf(v.w, fa[4 * i + 3], a3);
            if (FUSED_SWIGLU) {
              b0 = fmaf(v.x, fb[4 * i], b0);
              b1 = fmaf(v.y, fb[4 * i + 1], b1);
              b2 = fmaf(v.z, fb[4 * i + 2], b2);
              b3 = fmaf(v.w, fb[4 * i + 3], b3);
            }
          }
          acc_a[j] += 1.f * ((a0 + a1) + (a2 + a3));  // group scale 1 (exact)
          if (FUSED_SWIGLU) acc_b[j] += 1.f * ((b0 + b1) + (b2 + b3));
        }
      }
    }
#pragma unroll
    for (int j = 0; j < NT; j++) {
      float a = acc_a[j], b = acc_b[j];
      if (LPR < 32) {  // mmvq_f32_kernel's xor-16 step with an idle partner
        a = __fadd_rn(a, 0.f);
        b = __fadd_rn(b, 0.f);
      }
#pragma unroll
      for (int o = LPR / 2; o > 0; o >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, o);
        b += __shfl_xor_sync(0xffffffffu, b, o);
      }
      if (l == 0 && valid && j < nt) {
        const int slot = tb + j;
        y[(long long)slot * nrows + row] =
            FUSED_SWIGLU ? (a / (1.f + expf(-a))) * b : a;
      }
    }
  }
}

// D3-7 lever 1 (v2): mmvq_f32_kernel with the activations staged in shared
// memory, for calls with many tokens per expert (prefill). The per-lane
// arithmetic is mmvq_f32_kernel's, statement for statement (lane l of the warp
// owning a row handles groups l, l+32, ... in ascending order for NT=8 tokens
// per pass; same fma chains, same accumulation, same xor-shuffle reduction,
// same epilogue); only the source of x changes: instead of every row-warp
// reading each token's fp32 row from global/L2 (the old kernel's limit: ~118 GB
// of L2 reads per 1,800-token layer), a block of 16 row-warps stages 8 tokens
// x 1,024 values (32 groups = one group per lane) once per chunk into shared
// memory, padded to 36 floats per lane so the per-lane float4 reads are
// bank-conflict-free; the weight decode is issued before the barrier so its
// loads overlap the staging. Unfused calls (down projection) give each warp two
// rows of the matrix (PAIR) so every staged value feeds two dot products. Same
// file and flags as mmvq_f32_kernel; bit-identity is verified by tests (D3-7,
// tests/quantization/pascal_gguf).
constexpr int TL_ROWS = 16, TL_NT = 8, TL_PAD = 36;
template <int QT, bool FUSED_SWIGLU, bool PAIR, int ACT = 0>
__global__ void __launch_bounds__(32 * TL_ROWS) mmvq_f32_tiled_kernel(
    const uint8_t* __restrict__ raw, long long expert_stride, long long off_a,
    long long off_b, const float* __restrict__ x, int k, int nrows,
    const int* __restrict__ tok_idx, const int* __restrict__ tok_start,
    float* __restrict__ y, const uint32_t* __restrict__ grid_g,
    const int* __restrict__ slots, float act_beta, float act_linear_beta) {
  constexpr int NT = TL_NT;
  __shared__ uint32_t grid_s[QT == 3 ? 512 : QT == 4 ? 256 : 1];
  __shared__ __align__(16) float Xs[NT][32][TL_PAD];
  const int tid = threadIdx.x;
  if (QT == 3) {
    for (int i = tid; i < 512; i += 32 * TL_ROWS) grid_s[i] = grid_g[i];
  }
  if (QT == 4) {
    for (int i = tid; i < 256; i += 32 * TL_ROWS)
      grid_s[i] = grid_g[IQ3XXS_GRID_OFFSET + i];
  }
  const int e = blockIdx.y;
  const int t0 = tok_start[e], t1 = tok_start[e + 1];
  if (t1 <= t0) return;  // uniform per block
  const int warp = tid >> 5, lane = tid & 31;
  // PAIR (unfused only): the warp also computes a second row of the same matrix
  // (row + TL_ROWS) through the 'b' path, so each staged activation feeds two
  // rows; each output's arithmetic is unchanged.
  constexpr bool TWO = FUSED_SWIGLU || PAIR;
  const int row = blockIdx.x * (PAIR ? 2 * TL_ROWS : TL_ROWS) + warp;
  const int row2 = row + TL_ROWS;
  const bool active =
      row < nrows;  // inactive warps still take part in the barriers
  const bool active2 = PAIR && row2 < nrows;
  const long long src = slots ? (long long)slots[e] : (long long)e;
  const uint8_t* wa = raw + src * expert_stride + off_a +
                      (long long)(active ? row : 0) * row_bytes<QT>(k);
  const uint8_t* wb =
      PAIR ? raw + src * expert_stride + off_a +
                 (long long)(active2 ? row2 : 0) * row_bytes<QT>(k)
           : raw + src * expert_stride + off_b +
                 (long long)(active ? row : 0) * row_bytes<QT>(k);
  const int ngroups = k / 32;
  const int nchunks = (ngroups + 31) / 32;
  for (int tb = t0; tb < t1; tb += NT) {
    const int nt = min(NT, t1 - tb);
    float acc_a[NT], acc_b[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
      acc_a[j] = 0.f;
      acc_b[j] = 0.f;
    }
    for (int c = 0; c < nchunks; c++) {
      __syncthreads();  // previous chunk's readers are done (and grid_s
                        // visible)
      const int gc = min(32, ngroups - c * 32);  // groups in this chunk
      for (int i = tid; i < NT * 256;
           i +=
           32 * TL_ROWS) {  // NT tokens x 256 float4 (1,024 values) per chunk
        const int j = i >> 8, f = i & 255, l = f >> 3, q = f & 7;
        if (j < nt && l < gc) {
          const int t = tok_idx[tb + j];
          *reinterpret_cast<float4*>(&Xs[j][l][4 * q]) =
              *reinterpret_cast<const float4*>(
                  x + (long long)t * k + (long long)(c * 32 + l) * 32 + 4 * q);
        }
      }
      const int g = c * 32 + lane;
      const bool work = active && lane < gc;
      int w[8];
      float sc = 0.f;  // weight decode overlaps the activation staging
      int wb_[8];
      float sc2 = 0.f;
      if constexpr (QT <= 4) {
        if (work) {
          load_group<QT>(wa, g, grid_s, w, sc);
          if (TWO) load_group<QT>(wb, g, grid_s, wb_, sc2);
        }
      }
      __syncthreads();
      if (work) {
        float fa[32], fb[32];
        if constexpr (QT <= 4) {
#pragma unroll
          for (int i = 0; i < 8; i++) {
            fa[4 * i] = (float)(int8_t)(w[i]);
            fa[4 * i + 1] = (float)(int8_t)(w[i] >> 8);
            fa[4 * i + 2] = (float)(int8_t)(w[i] >> 16);
            fa[4 * i + 3] = (float)(int8_t)(w[i] >> 24);
          }
          if (TWO) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
              fb[4 * i] = (float)(int8_t)(wb_[i]);
              fb[4 * i + 1] = (float)(int8_t)(wb_[i] >> 8);
              fb[4 * i + 2] = (float)(int8_t)(wb_[i] >> 16);
              fb[4 * i + 3] = (float)(int8_t)(wb_[i] >> 24);
            }
          }
        } else {
          sc = group_f32<QT>(wa, g, grid_s, fa);
          if (TWO) sc2 = group_f32<QT>(wb, g, grid_s, fb);
        }
#pragma unroll
        for (int j = 0; j < NT; j++) {
          if (j < nt) {
            const float4* xr = reinterpret_cast<const float4*>(&Xs[j][lane][0]);
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, b0 = 0.f, b1 = 0.f,
                  b2 = 0.f, b3 = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) {
              const float4 v = xr[i];
              a0 = fmaf(v.x, fa[4 * i], a0);
              a1 = fmaf(v.y, fa[4 * i + 1], a1);
              a2 = fmaf(v.z, fa[4 * i + 2], a2);
              a3 = fmaf(v.w, fa[4 * i + 3], a3);
              if (TWO) {
                b0 = fmaf(v.x, fb[4 * i], b0);
                b1 = fmaf(v.y, fb[4 * i + 1], b1);
                b2 = fmaf(v.z, fb[4 * i + 2], b2);
                b3 = fmaf(v.w, fb[4 * i + 3], b3);
              }
            }
            acc_a[j] += sc * ((a0 + a1) + (a2 + a3));
            if (TWO) acc_b[j] += sc2 * ((b0 + b1) + (b2 + b3));
          }
        }
      }
    }
#pragma unroll
    for (int j = 0; j < NT; j++) {
      float a = acc_a[j], b = acc_b[j];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, o);
        b += __shfl_xor_sync(0xffffffffu, b, o);
      }
      if (active && lane == 0 && j < nt) {
        const int slot = tb + j;
        y[(long long)slot * nrows + row] =
            FUSED_SWIGLU
                ? (ACT == 1 ? situ_pair(a, b, act_beta, act_linear_beta)
                            : (a / (1.f + expf(-a))) * b)
                : a;
        if (active2) y[(long long)slot * nrows + row2] = b;
      }
    }
  }
}

// K-quant experts with the rows staged in shared memory (Q6_K by default): each
// warp copies its rows (one contiguous span, 2-byte aligned) with coalesced
// 16-bit loads, then decodes groups from shared memory. A Q6_K group shares its
// ql bytes with one other group and its qh bytes with three, so decoding
// straight from global memory re-reads ~2.7x the block through uncached loads
// (sm_61 global loads bypass L1). Decode expressions, per-lane group
// assignment, fma chains and the reduction are those of mmvq_f32_kq_kernel, so
// the output is bit-identical.
template <int QT, int NT, bool FUSED_SWIGLU, int LPR>
__global__ void __launch_bounds__(128)
    mmvq_f32_kq_smem_kernel(const uint8_t* __restrict__ raw,
                            long long expert_stride, long long off_a,
                            long long off_b, const float* __restrict__ x, int k,
                            int nrows, const int* __restrict__ tok_idx,
                            const int* __restrict__ tok_start,
                            float* __restrict__ y,
                            const int* __restrict__ slots) {
  static_assert(LPR == 32 || LPR == 16, "16 or 32 lanes per row");
  constexpr int RPW = 32 / LPR;
  extern __shared__ __align__(16) uint8_t q6_smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int l = lane % LPR;
  const int row0 = (blockIdx.x * 4 + warp) * RPW;
  const int row = row0 + lane / LPR;
  const bool valid = row < nrows;
  const int e = blockIdx.y;
  const int t0 = tok_start[e], t1 = tok_start[e + 1];
  const long long src = slots ? (long long)slots[e] : (long long)e;
  const int rb = (int)row_bytes<QT>(k);
  const int nvalid = max(0, min(RPW, nrows - row0));
  // Q6_K rows (210 * k / 256 bytes) are 2-byte aligned: 16-bit copies; Q4_K /
  // Q5_K rows are multiples of 16 bytes and the dispatch requires 16-byte
  // alignment: 16-byte copies, and the vector decode reads shared memory.
  const int span = nvalid * rb;
  constexpr int NM = FUSED_SWIGLU ? 2 : 1;
  uint8_t* wsm = q6_smem + (size_t)warp * NM * RPW * rb;
#pragma unroll
  for (int m = 0; m < NM; m++) {
    const uint8_t* g8 =
        raw + src * expert_stride + (m ? off_b : off_a) + (long long)row0 * rb;
    uint8_t* s8 = wsm + (size_t)m * RPW * rb;
    if constexpr (QT == 11) {
      const unsigned short* gsrc = reinterpret_cast<const unsigned short*>(g8);
      unsigned short* sdst = reinterpret_cast<unsigned short*>(s8);
      for (int i = lane; i < span / 2; i += 32) sdst[i] = gsrc[i];
    } else {
      const uint4* gsrc = reinterpret_cast<const uint4*>(g8);
      uint4* sdst = reinterpret_cast<uint4*>(s8);
      for (int i = lane; i < span / 16; i += 32) sdst[i] = gsrc[i];
    }
  }
  __syncwarp();
  const uint8_t* wa = wsm + (size_t)(lane / LPR) * rb;
  const uint8_t* wb = wa + (size_t)RPW * rb;
  const int ngroups = valid ? k / 32 : 0;
  for (int tb = t0; tb < t1; tb += NT) {
    const int nt = min(NT, t1 - tb);
    float acc_a[NT], acc_b[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
      acc_a[j] = 0.f;
      acc_b[j] = 0.f;
    }
    for (int g = l; g < ngroups; g += LPR) {
      float fa[32], fb[32];
      if constexpr (QT == 11) {
        q6k_group_smem(wa, g, fa);
        if (FUSED_SWIGLU) q6k_group_smem(wb, g, fb);
      } else {
        decode_group_f32_vec<QT>(wa, g, fa);
        if (FUSED_SWIGLU) decode_group_f32_vec<QT>(wb, g, fb);
      }
#pragma unroll
      for (int j = 0; j < NT; j++) {
        if (j < nt) {
          const int t = tok_idx[tb + j];
          const float4* xr =
              reinterpret_cast<const float4*>(x + (long long)t * k + g * 32);
          float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, b0 = 0.f, b1 = 0.f,
                b2 = 0.f, b3 = 0.f;
#pragma unroll
          for (int i = 0; i < 8; i++) {
            const float4 v = xr[i];
            a0 = fmaf(v.x, fa[4 * i], a0);
            a1 = fmaf(v.y, fa[4 * i + 1], a1);
            a2 = fmaf(v.z, fa[4 * i + 2], a2);
            a3 = fmaf(v.w, fa[4 * i + 3], a3);
            if (FUSED_SWIGLU) {
              b0 = fmaf(v.x, fb[4 * i], b0);
              b1 = fmaf(v.y, fb[4 * i + 1], b1);
              b2 = fmaf(v.z, fb[4 * i + 2], b2);
              b3 = fmaf(v.w, fb[4 * i + 3], b3);
            }
          }
          acc_a[j] += 1.f * ((a0 + a1) + (a2 + a3));  // group scale 1 (exact)
          if (FUSED_SWIGLU) acc_b[j] += 1.f * ((b0 + b1) + (b2 + b3));
        }
      }
    }
#pragma unroll
    for (int j = 0; j < NT; j++) {
      float a = acc_a[j], b = acc_b[j];
      if (LPR < 32) {  // mmvq_f32_kernel's xor-16 step with an idle partner
        a = __fadd_rn(a, 0.f);
        b = __fadd_rn(b, 0.f);
      }
#pragma unroll
      for (int o = LPR / 2; o > 0; o >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, o);
        b += __shfl_xor_sync(0xffffffffu, b, o);
      }
      if (l == 0 && valid && j < nt) {
        const int slot = tb + j;
        y[(long long)slot * nrows + row] =
            FUSED_SWIGLU ? (a / (1.f + expf(-a))) * b : a;
      }
    }
  }
}

// mmvq_f32_tiled_kernel for K-quant experts (QT 9..11, SwiGLU or unfused),
// bit-identical to it: same staging, same per-lane group assignment, same fma
// chains, accumulation and xor-shuffle reduction. Differences are only in who
// loads and when: (1) weights are decoded with vector loads
// (decode_group_f32_vec); (2) HOIST (K <= 1,024, one chunk): a lane's group is
// decoded once and kept in registers for all of the expert's tokens instead of
// once per 8-token pass; (3) LPR = 16 (K <= 512): a warp serves two row sets
// (lanes 0-15 / 16-31) instead of leaving half of its lanes idle; the reduction
// first adds the +0 of mmvq_f32_tiled_kernel's idle partner lane (xor 16).
template <int QT, bool FUSED_SWIGLU, bool PAIR, int LPR, bool HOIST, int ROWS>
__global__ void __launch_bounds__(32 * ROWS)
    mmvq_f32_tiled_kq_kernel(const uint8_t* __restrict__ raw,
                             long long expert_stride, long long off_a,
                             long long off_b, const float* __restrict__ x,
                             int k, int nrows, const int* __restrict__ tok_idx,
                             const int* __restrict__ tok_start,
                             float* __restrict__ y,
                             const int* __restrict__ slots) {
  static_assert(QT >= 9 && QT <= 11, "K-quant formats only");
  static_assert(LPR == 32 || LPR == 16, "16 or 32 lanes per row");
  constexpr int NT = TL_NT, RPW = 32 / LPR, R = ROWS * RPW;
  __shared__ __align__(16) float Xs[NT][32][TL_PAD];
  const int tid = threadIdx.x;
  const int e = blockIdx.y;
  const int t0 = tok_start[e], t1 = tok_start[e + 1];
  if (t1 <= t0) return;  // uniform per block
  const int warp = tid >> 5, lane = tid & 31;
  const int l = lane % LPR, slot_in_block = warp * RPW + lane / LPR;
  constexpr bool TWO = FUSED_SWIGLU || PAIR;
  const int row = blockIdx.x * (PAIR ? 2 * R : R) + slot_in_block;
  const int row2 = row + R;
  const bool active = row < nrows;
  const bool active2 = PAIR && row2 < nrows;
  const long long src = slots ? (long long)slots[e] : (long long)e;
  const uint8_t* wa = raw + src * expert_stride + off_a +
                      (long long)(active ? row : 0) * row_bytes<QT>(k);
  const uint8_t* wb =
      PAIR ? raw + src * expert_stride + off_a +
                 (long long)(active2 ? row2 : 0) * row_bytes<QT>(k)
           : raw + src * expert_stride + off_b +
                 (long long)(active ? row : 0) * row_bytes<QT>(k);
  const int ngroups = k / 32;
  const int nchunks = (ngroups + 31) / 32;
  float fa[32], fb[32];
  if (HOIST) {  // one chunk: decode this lane's group once (inactive rows
                // decode row 0; their results are never stored)
    if (active && l < ngroups) {
      decode_group_f32_vec<QT>(wa, l, fa);
      if (TWO) decode_group_f32_vec<QT>(wb, l, fb);
    }
  }
  for (int tb = t0; tb < t1; tb += NT) {
    const int nt = min(NT, t1 - tb);
    float acc_a[NT], acc_b[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
      acc_a[j] = 0.f;
      acc_b[j] = 0.f;
    }
    for (int c = 0; c < nchunks; c++) {
      __syncthreads();
      const int gc = min(32, ngroups - c * 32);
      for (int i = tid; i < NT * 256; i += 32 * ROWS) {
        const int j = i >> 8, f = i & 255, gl = f >> 3, q = f & 7;
        if (j < nt && gl < gc) {
          const int t = tok_idx[tb + j];
          *reinterpret_cast<float4*>(&Xs[j][gl][4 * q]) =
              *reinterpret_cast<const float4*>(
                  x + (long long)t * k + (long long)(c * 32 + gl) * 32 + 4 * q);
        }
      }
      const bool work = active && l < gc;
      if (!HOIST && work) {
        const int g = c * 32 + l;
        decode_group_f32_vec<QT>(wa, g, fa);
        if (TWO) decode_group_f32_vec<QT>(wb, g, fb);
      }
      __syncthreads();
      if (work) {
#pragma unroll
        for (int j = 0; j < NT; j++) {
          if (j < nt) {
            const float4* xr = reinterpret_cast<const float4*>(&Xs[j][l][0]);
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, b0 = 0.f, b1 = 0.f,
                  b2 = 0.f, b3 = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) {
              const float4 v = xr[i];
              a0 = fmaf(v.x, fa[4 * i], a0);
              a1 = fmaf(v.y, fa[4 * i + 1], a1);
              a2 = fmaf(v.z, fa[4 * i + 2], a2);
              a3 = fmaf(v.w, fa[4 * i + 3], a3);
              if (TWO) {
                b0 = fmaf(v.x, fb[4 * i], b0);
                b1 = fmaf(v.y, fb[4 * i + 1], b1);
                b2 = fmaf(v.z, fb[4 * i + 2], b2);
                b3 = fmaf(v.w, fb[4 * i + 3], b3);
              }
            }
            acc_a[j] += 1.f * ((a0 + a1) + (a2 + a3));
            if (TWO) acc_b[j] += 1.f * ((b0 + b1) + (b2 + b3));
          }
        }
      }
    }
#pragma unroll
    for (int j = 0; j < NT; j++) {
      float a = acc_a[j], b = acc_b[j];
      if (LPR < 32) {
        a = __fadd_rn(a, 0.f);
        b = __fadd_rn(b, 0.f);
      }
#pragma unroll
      for (int o = LPR / 2; o > 0; o >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, o);
        b += __shfl_xor_sync(0xffffffffu, b, o);
      }
      if (active && l == 0 && j < nt) {
        const int slot = tb + j;
        y[(long long)slot * nrows + row] =
            FUSED_SWIGLU ? (a / (1.f + expf(-a))) * b : a;
        if (active2) y[(long long)slot * nrows + row2] = b;
      }
    }
  }
}

// Expert GEMM for K-quant experts (prefill; opt-in PASCAL_GGUF_EXPERT_GEMM=1):
// register-tiled fp32 FMA. Per k-step (one 32-value group), the block decodes
// its 64 rows (x2 for the fused gate/up pair) to fp32 in shared memory with the
// exact ggml values (decode_group_f32_vec) and stages BM tokens' activations;
// each of the 128 threads owns BM/8 tokens x 4 rows. Every output is one fma
// chain over k = 0..K-1 in order: deterministic and independent of how many
// tokens share the call (no split-K), but NOT bit-identical to the mmvq kernels
// (they split K over 32 lanes).
template <int QT, bool FUSED, int BM>
__global__ void __launch_bounds__(128)
    moe_gemm_f32_kq_kernel(const uint8_t* __restrict__ raw,
                           long long expert_stride, long long off_a,
                           long long off_b, const float* __restrict__ x, int k,
                           int nrows, const int* __restrict__ tok_idx,
                           const int* __restrict__ tok_start,
                           float* __restrict__ y,
                           const int* __restrict__ slots) {
  static_assert(QT >= 9 && QT <= 11, "K-quant formats only");
  constexpr int BN = 64, BK = 32, TM = BM / 8, TN = 4, NW = FUSED ? 2 : 1;
  __shared__ __align__(16) float Xs[BK][BM];
  __shared__ __align__(16) float Ws[NW][BK][BN];
  const int tid = threadIdx.x;
  const int e = blockIdx.y;
  const int t0 = tok_start[e], t1 = tok_start[e + 1];
  if (t1 <= t0) return;
  const int n0 = blockIdx.x * BN;
  const long long src = slots ? (long long)slots[e] : (long long)e;
  const long long rb = row_bytes<QT>(k);
  // decode assignment: thread -> (matrix, row) ; unfused uses threads 0..63
  const int dm = tid / BN, dn = tid % BN;
  const bool dec = dm < NW && n0 + dn < nrows;
  const uint8_t* wrow = raw + src * expert_stride + (dm == 1 ? off_b : off_a) +
                        (long long)(dec ? n0 + dn : 0) * rb;
  const int tm = tid % 8, tn = tid / 8;  // 8 x 16 thread grid
  const int ngroups = k / BK;
  for (int tb = t0; tb < t1; tb += BM) {
    const int nt = min(BM, t1 - tb);
    float acc[NW][TM][TN];
#pragma unroll
    for (int w = 0; w < NW; w++)
#pragma unroll
      for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < TN; j++) acc[w][i][j] = 0.f;
    for (int g = 0; g < ngroups; g++) {
      __syncthreads();
      // stage activations: BM tokens x 32 values = BM * 8 float4
      for (int i = tid; i < BM * 8; i += 128) {
        const int m = i >> 3, q = i & 7;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (m < nt)
          v = *reinterpret_cast<const float4*>(
              x + (long long)tok_idx[tb + m] * k + g * BK + 4 * q);
        Xs[4 * q][m] = v.x;
        Xs[4 * q + 1][m] = v.y;
        Xs[4 * q + 2][m] = v.z;
        Xs[4 * q + 3][m] = v.w;
      }
      if (dm < NW) {
        float f[32];
        if (dec) {
          decode_group_f32_vec<QT>(wrow, g, f);
        } else {
#pragma unroll
          for (int i = 0; i < 32; i++) f[i] = 0.f;
        }
#pragma unroll
        for (int i = 0; i < 32; i++) Ws[dm][i][dn] = f[i];
      }
      __syncthreads();
#pragma unroll 8
      for (int kk = 0; kk < BK; kk++) {
        float xv[TM];
#pragma unroll
        for (int i = 0; i < TM; i += 2) {
          const float2 t2 =
              *reinterpret_cast<const float2*>(&Xs[kk][tm * TM + i]);
          xv[i] = t2.x;
          xv[i + 1] = t2.y;
        }
#pragma unroll
        for (int w = 0; w < NW; w++) {
          const float4 wv =
              *reinterpret_cast<const float4*>(&Ws[w][kk][tn * TN]);
#pragma unroll
          for (int i = 0; i < TM; i++) {
            acc[w][i][0] = fmaf(xv[i], wv.x, acc[w][i][0]);
            acc[w][i][1] = fmaf(xv[i], wv.y, acc[w][i][1]);
            acc[w][i][2] = fmaf(xv[i], wv.z, acc[w][i][2]);
            acc[w][i][3] = fmaf(xv[i], wv.w, acc[w][i][3]);
          }
        }
      }
    }
#pragma unroll
    for (int i = 0; i < TM; i++) {
      const int m = tm * TM + i;
      if (m >= nt) continue;
#pragma unroll
      for (int j = 0; j < TN; j++) {
        const int n = n0 + tn * TN + j;
        if (n >= nrows) continue;
        const float a = acc[0][i][j];
        y[(long long)(tb + m) * nrows + n] =
            FUSED ? (a / (1.f + expf(-a))) * acc[NW - 1][i][j] : a;
      }
    }
  }
}

// D3-7 lever 3: mmvq_f32_kernel for few tokens per expert (decode), activations
// staged in shared memory. Same per-lane arithmetic as mmvq_f32_kernel (lane l:
// groups l, l+32, ... ascending; same fma chains / accumulation / xor-shuffle /
// epilogue) with NT in {1, 2, 4}; the block (16 row-warps; unfused: two rows
// per warp) stages the pass's NT tokens over the FULL K once (one barrier per
// pass instead of every row-warp reading each token's row from L2).
constexpr int SD_ROWS = 16, SD_PAD = 36;
template <int QT, bool FUSED_SWIGLU, bool PAIR, int NT, int ACT = 0>
__global__ void __launch_bounds__(32 * SD_ROWS) mmvq_f32_smallt_kernel(
    const uint8_t* __restrict__ raw, long long expert_stride, long long off_a,
    long long off_b, const float* __restrict__ x, int k, int nrows,
    const int* __restrict__ tok_idx, const int* __restrict__ tok_start,
    float* __restrict__ y, const uint32_t* __restrict__ grid_g,
    const int* __restrict__ slots, float act_beta, float act_linear_beta) {
  extern __shared__ __align__(16) float Xd[];  // [NT][ngroups][SD_PAD]
  __shared__ uint32_t grid_s[QT == 3 ? 512 : QT == 4 ? 256 : 1];
  constexpr bool TWO = FUSED_SWIGLU || PAIR;
  const int tid = threadIdx.x;
  if (QT == 3) {
    for (int i = tid; i < 512; i += 32 * SD_ROWS) grid_s[i] = grid_g[i];
  }
  if (QT == 4) {
    for (int i = tid; i < 256; i += 32 * SD_ROWS)
      grid_s[i] = grid_g[IQ3XXS_GRID_OFFSET + i];
  }
  const int e = blockIdx.y;
  const int t0 = tok_start[e], t1 = tok_start[e + 1];
  if (t1 <= t0) return;  // uniform per block
  const int warp = tid >> 5, lane = tid & 31;
  const int row = blockIdx.x * (PAIR ? 2 * SD_ROWS : SD_ROWS) + warp;
  const int row2 = row + SD_ROWS;
  const bool active = row < nrows;
  const bool active2 = PAIR && row2 < nrows;
  const long long src = slots ? (long long)slots[e] : (long long)e;
  const uint8_t* wa = raw + src * expert_stride + off_a +
                      (long long)(active ? row : 0) * row_bytes<QT>(k);
  const uint8_t* wb =
      PAIR ? raw + src * expert_stride + off_a +
                 (long long)(active2 ? row2 : 0) * row_bytes<QT>(k)
           : raw + src * expert_stride + off_b +
                 (long long)(active ? row : 0) * row_bytes<QT>(k);
  const int ngroups = k / 32;
  for (int tb = t0; tb < t1; tb += NT) {
    const int nt = min(NT, t1 - tb);
    __syncthreads();  // previous pass's readers done (and grid_s visible)
    for (int i = tid; i < nt * ngroups * 8; i += 32 * SD_ROWS) {
      const int j = i / (ngroups * 8), f = i - j * (ngroups * 8), gg = f >> 3,
                q = f & 7;
      const int t = tok_idx[tb + j];
      *reinterpret_cast<float4*>(
          &Xd[((long long)j * ngroups + gg) * SD_PAD + 4 * q]) =
          *reinterpret_cast<const float4*>(x + (long long)t * k +
                                           (long long)gg * 32 + 4 * q);
    }
    __syncthreads();
    float acc_a[NT], acc_b[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) {
      acc_a[j] = 0.f;
      acc_b[j] = 0.f;
    }
    if (active) {
      for (int g = lane; g < ngroups; g += 32) {
        float fa[32], fb[32];
        const float sc = group_f32<QT>(wa, g, grid_s, fa);
        float sc2 = 0.f;
        if (TWO) sc2 = group_f32<QT>(wb, g, grid_s, fb);
#pragma unroll
        for (int j = 0; j < NT; j++) {
          if (j < nt) {
            const float4* xr = reinterpret_cast<const float4*>(
                &Xd[((long long)j * ngroups + g) * SD_PAD]);
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, b0 = 0.f, b1 = 0.f,
                  b2 = 0.f, b3 = 0.f;
#pragma unroll
            for (int i = 0; i < 8; i++) {
              const float4 v = xr[i];
              a0 = fmaf(v.x, fa[4 * i], a0);
              a1 = fmaf(v.y, fa[4 * i + 1], a1);
              a2 = fmaf(v.z, fa[4 * i + 2], a2);
              a3 = fmaf(v.w, fa[4 * i + 3], a3);
              if (TWO) {
                b0 = fmaf(v.x, fb[4 * i], b0);
                b1 = fmaf(v.y, fb[4 * i + 1], b1);
                b2 = fmaf(v.z, fb[4 * i + 2], b2);
                b3 = fmaf(v.w, fb[4 * i + 3], b3);
              }
            }
            acc_a[j] += sc * ((a0 + a1) + (a2 + a3));
            if (TWO) acc_b[j] += sc2 * ((b0 + b1) + (b2 + b3));
          }
        }
      }
    }
#pragma unroll
    for (int j = 0; j < NT; j++) {
      float a = acc_a[j], b = acc_b[j];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, o);
        b += __shfl_xor_sync(0xffffffffu, b, o);
      }
      if (active && lane == 0 && j < nt) {
        const int slot = tb + j;
        y[(long long)slot * nrows + row] =
            FUSED_SWIGLU
                ? (ACT == 1 ? situ_pair(a, b, act_beta, act_linear_beta)
                            : (a / (1.f + expf(-a))) * b)
                : a;
        if (active2) y[(long long)slot * nrows + row2] = b;
      }
    }
  }
}

// per-32 absmax/127 quantization of fp32 rows x[rows, k] -> int8 + fp32 scale
// (ggml quantize_q8_1 semantics)
__global__ void quant_kernel(const float* __restrict__ x,
                             int8_t* __restrict__ q, float* __restrict__ d,
                             int k, long long groups) {
  const long long gi =
      (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (gi >= groups) return;
  const int lane = threadIdx.x & 31;
  const float v = x[gi * 32 + lane];
  float m = fabsf(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  const float sc = m / 127.f;
  const float inv = sc > 0.f ? 1.f / sc : 0.f;
  q[gi * 32 + lane] = (int8_t)__float2int_rn(v * inv);
  if (lane == 0) d[gi] = sc;
}
// D3-5 device-side MoE dispatch (full expert residency). One block. ids: [P]
// routed expert per (token, router slot) pair, P = T * k; ids outside [0, E)
// (e.g. -1 = padding) are unrouted. Outputs: uniq[n_max] (ascending expert ids
// of the routed experts, tail 0), starts[n_max + 1] (group starts into tok;
// tail = number of routed pairs), tok[P] (token index of each routed pair,
// grouped by expert), pos[P] (group position of pair p, -1 if unrouted). Within
// an expert the pair order follows atomic arrival; every consumer is
// order-independent (each pair is computed on its own and the combine reads
// through pos), so outputs do not depend on it.
template <typename IT>
__global__ void __launch_bounds__(1024)
    moe_dispatch_kernel(const IT* __restrict__ ids, int P, int k, int E,
                        int n_max, int* __restrict__ uniq,
                        int* __restrict__ starts, int* __restrict__ tok,
                        int* __restrict__ pos) {
  extern __shared__ int sm[];
  int* cnt = sm;          // [E]
  int* off = sm + E;      // [E] exclusive offsets, then cursors
  int* rnk = sm + 2 * E;  // [E] rank among routed experts
  __shared__ int wsum[32], wcnt[32], tot_pairs, tot_uniq;
  for (int e = threadIdx.x; e < E; e += blockDim.x) cnt[e] = 0;
  __syncthreads();
  for (int p = threadIdx.x; p < P; p += blockDim.x) {
    const long long id = (long long)ids[p];
    if (id >= 0 && id < E) atomicAdd(&cnt[id], 1);
  }
  __syncthreads();
  // block-wide exclusive scans over experts (chunks of blockDim.x), of counts
  // and of "has tokens"
  int carry_p = 0, carry_u = 0;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5,
            nw = (blockDim.x + 31) >> 5;
  for (int base = 0; base < E; base += blockDim.x) {
    const int e = base + threadIdx.x;
    const int c = e < E ? cnt[e] : 0, u = c > 0;
    int ic = c, iu = u;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int tc = __shfl_up_sync(0xffffffffu, ic, o),
                tu = __shfl_up_sync(0xffffffffu, iu, o);
      if (lane >= o) {
        ic += tc;
        iu += tu;
      }
    }
    if (lane == 31) {
      wsum[warp] = ic;
      wcnt[warp] = iu;
    }
    __syncthreads();
    if (warp == 0) {
      int a = lane < nw ? wsum[lane] : 0, b = lane < nw ? wcnt[lane] : 0;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int ta = __shfl_up_sync(0xffffffffu, a, o),
                  tb = __shfl_up_sync(0xffffffffu, b, o);
        if (lane >= o) {
          a += ta;
          b += tb;
        }
      }
      if (lane < nw) {
        wsum[lane] = a;
        wcnt[lane] = b;
      }
    }
    __syncthreads();
    const int pre_c = (warp ? wsum[warp - 1] : 0) + ic - c,
              pre_u = (warp ? wcnt[warp - 1] : 0) + iu - u;
    if (e < E) {
      off[e] = carry_p + pre_c;
      rnk[e] = carry_u + pre_u;
    }
    carry_p += wsum[nw - 1];
    carry_u += wcnt[nw - 1];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    tot_pairs = carry_p;
    tot_uniq = carry_u;
  }
  __syncthreads();
  for (int e = threadIdx.x; e < E; e += blockDim.x)
    if (cnt[e] > 0 && rnk[e] < n_max) {
      uniq[rnk[e]] = e;
      starts[rnk[e]] = off[e];
    }
  for (int j = tot_uniq + threadIdx.x; j < n_max; j += blockDim.x) {
    uniq[j] = 0;
    starts[j] = tot_pairs;
  }
  if (threadIdx.x == 0) starts[n_max] = tot_pairs;
  __syncthreads();
  for (int p = threadIdx.x; p < P; p += blockDim.x) {
    const long long id = (long long)ids[p];
    if (id >= 0 && id < E) {
      const int q = atomicAdd(&off[id], 1);
      tok[q] = p / k;
      pos[p] = q;
    } else {
      pos[p] = -1;
    }
  }
}

// D3-9 static residency (opt-in): maps the dispatch's unique experts to pool
// slots and fills the misses on the device. slot_of[e] >= 0: expert e is
// resident at that pool slot; slot_of[e] = -1 - k: expert e is host row k of
// `host` (pinned host memory read through its device pointer = zero-copy over
// PCIe). Every unique entry j gets slots_out[j]; a miss takes staging slot
// staging0 + m (m = its rank among the call's misses, so distinct misses never
// share a slot) and its eb bytes are copied there by gridDim.y blocks; padding
// entries (empty groups) get resident slot 0. The staging slots lie before the
// pool view in the same allocation (negative slot indices; the MMVQ kernels
// address raw + (long long)slot * expert_stride). Bytes are copied unchanged,
// so the kernels compute exactly what they compute on a resident copy. counters
// (optional, int64[2]): += misses, += unique routed experts.
template <typename VT>
__global__ void __launch_bounds__(256)
    moe_static_slots_kernel(uint8_t* __restrict__ raw, long long eb,
                            const int* __restrict__ uniq,
                            const int* __restrict__ starts,
                            const int* __restrict__ slot_of,
                            const uint8_t* __restrict__ host, int staging0,
                            int n_staging, int* __restrict__ slots_out,
                            unsigned long long* __restrict__ counters) {
  const int j = blockIdx.x;
  const bool pad = starts[j] == starts[j + 1];
  const int s = pad ? 0 : slot_of[uniq[j]];
  if (s >= 0) {
    if (blockIdx.y == 0 && threadIdx.x == 0) {
      slots_out[j] = s;
      if (counters && !pad) atomicAdd(&counters[1], 1ull);
    }
    return;
  }
  __shared__ int before;
  if (threadIdx.x == 0) before = 0;
  __syncthreads();
  int c = 0;
  for (int i = threadIdx.x; i < j; i += blockDim.x)
    c += (starts[i] != starts[i + 1]) && slot_of[uniq[i]] < 0;
  if (c) atomicAdd(&before, c);
  __syncthreads();
  if (before >= n_staging)
    __trap();  // layout invariant (misses per call <= staging slots); never
               // silent corruption
  const int dst_slot = staging0 + before;
  if (blockIdx.y == 0 && threadIdx.x == 0) {
    slots_out[j] = dst_slot;
    if (counters) {
      atomicAdd(&counters[0], 1ull);
      atomicAdd(&counters[1], 1ull);
    }
  }
  const long long n = eb / (long long)sizeof(VT);
  const long long per = (n + gridDim.y - 1) / gridDim.y,
                  b0 = (long long)blockIdx.y * per,
                  b1 = b0 + per < n ? b0 + per : n;
  const VT* __restrict__ src =
      reinterpret_cast<const VT*>(host + (long long)(-1 - s) * eb);
  VT* __restrict__ dst = reinterpret_cast<VT*>(raw + (long long)dst_slot * eb);
  for (long long i = b0 + threadIdx.x; i < b1; i += blockDim.x) dst[i] = src[i];
}

// ---- DP4A expert GEMM for Q4_K / Q5_K / Q6_K (opt-in
// PASCAL_GGUF_EXPERT_DP4A=1)
//
// Activations are rounded per group of 32 to int8, q = round(x / s) with
// s = max|x| / 127 (llama.cpp's Q8_1), stored as 8 words plus {s, s * sum(q)}.
// A K-quant weight is d * sc * code - dmin * m (codes 0..15, Q5_K 0..31), so
//   dot = s * (d * sc) * dp4a(code, q) - (dmin * m) * (s * sum(q)).
// Block: 128 threads = 8 token groups x 16 row groups over a 32-token x 32-row
// tile; each output is one chain over K in order (independent of the other
// tokens of the call). Activations are NOT exact: outputs differ from the fp32
// kernels by the rounding.
__global__ void quantize_q8s_kernel(const float* __restrict__ x,
                                    uint32_t* __restrict__ xq,
                                    float2* __restrict__ sc, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v[32];
  const float4* p = reinterpret_cast<const float4*>(x + i * 32);
  float amax = 0.f;
#pragma unroll
  for (int k = 0; k < 8; k++) {
    const float4 a = p[k];
    v[4 * k] = a.x;
    v[4 * k + 1] = a.y;
    v[4 * k + 2] = a.z;
    v[4 * k + 3] = a.w;
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)),
                             fmaxf(fabsf(a.z), fabsf(a.w))));
  }
  const float s = amax / 127.f;
  const float inv = amax > 0.f ? 127.f / amax : 0.f;
  int sum = 0;
  uint32_t w[8];
#pragma unroll
  for (int k = 0; k < 8; k++) {
    uint32_t word = 0;
#pragma unroll
    for (int b = 0; b < 4; b++) {
      const int q = __float2int_rn(v[4 * k + b] * inv);
      sum += q;
      word |= (uint32_t)(q & 0xFF) << (8 * b);
    }
    w[k] = word;
  }
  uint4* o = reinterpret_cast<uint4*>(xq + i * 8);
  o[0] = make_uint4(w[0], w[1], w[2], w[3]);
  o[1] = make_uint4(w[4], w[5], w[6], w[7]);
  sc[i] = make_float2(s, s * (float)sum);
}

constexpr int DP_BM = 32, DP_KG = 4, DP_BN = 32;

template <int QT, bool FUSED, bool DENSE = false>
__global__ void __launch_bounds__(128)
    moe_dp4a_kq_kernel(const uint8_t* __restrict__ raw, long long expert_stride,
                       long long off_a, long long off_b,
                       const uint32_t* __restrict__ xq,
                       const float2* __restrict__ xsc, int ngroups, int nrows,
                       const int* __restrict__ tok_idx,
                       const int* __restrict__ tok_start, float* __restrict__ y,
                       const int* __restrict__ slots,
                       const uint32_t* table = nullptr, int tokens = 0) {
  static_assert(QT >= 0 && QT <= 11 && (DENSE || QT >= 9));
  static_assert(!DENSE || !FUSED);
  constexpr int BM = DP_BM, KG = DP_KG, BN = DP_BN;
  constexpr int TN = BN / 16, TM = BM / 8, NW = FUSED ? 2 : 1;
  constexpr int QB = qt_bytes(QT), CODES = QT == 10 ? 48 : 16;
  // [..][word][row]: the lanes of a warp read neighbouring rows, i.e.
  // neighbouring banks ([row][word] serializes them, 4x slower)
  __shared__ __align__(16) uint32_t Ws[KG][NW][8][BN];  // one code per byte
  __shared__ __align__(16) float2 Wd[KG][NW][BN];       // {d * sc, dmin * m}
  __shared__ __align__(16) uint32_t Xs[KG][BM][8];
  __shared__ float2 Xd[KG][BM];  // {s, s * sum(q)}
  // Q6_K: the current 210-byte block of each row, as 16-bit units
  __shared__ __align__(16)
      uint16_t Rh[QT == 11 ? NW : 1][QT == 11 ? BN : 1][QT == 11 ? 105 : 1];
  const int tid = threadIdx.x;
  const int e = blockIdx.y;
  // Dense blocks tile M independently instead of serializing all tokens
  // in a single expert. There is no token indirection or routing workspace.
  const int t0 = DENSE ? e * BM : tok_start[e];
  const int t1 = DENSE ? min(tokens, t0 + BM) : tok_start[e + 1];
  if (t1 <= t0) return;
  const long long src = slots ? (long long)slots[e] : (long long)e;
  const uint8_t* base = raw + src * expert_stride;
  const long long row_len = (long long)ngroups * 32 / qt_block(QT) * QB;
  const int row0 = blockIdx.x * BN;
  const int tg = tid >> 4, rg = tid & 15;
  for (int tb = t0; tb < t1; tb += BM) {
    const int nt = min(BM, t1 - tb);
    float acc[TM][TN][NW];
#pragma unroll
    for (int t = 0; t < TM; t++)
#pragma unroll
      for (int r = 0; r < TN; r++)
#pragma unroll
        for (int w = 0; w < NW; w++) acc[t][r][w] = 0.f;
    for (int g0 = 0; g0 < ngroups; g0 += KG) {
      __syncthreads();
      // weights: one item = (group pair, row, w); the pair shares 32 code
      // bytes (low / high nibbles)
      if constexpr (QT < 9) {
        const int r = tid % BN, k = tid / BN;
        const int g = g0 + k;
        int codes[8] = {};
        float scale = 0.f, minimum = 0.f;
        if (g < ngroups) {
          const uint8_t* rp = base + (long long)min(row0 + r, nrows - 1) * row_len;
          if constexpr (QT <= 4) {
            load_group<QT>(rp, g, table, codes, scale);
          } else {
            const uint8_t* b = rp + (long long)g * QB;
            constexpr bool five = QT == 6 || QT == 8;
            constexpr bool affine = QT >= 7;
            scale = h2f(b);
            minimum = affine ? -h2f(b + 2) : scale * (five ? 16.f : 8.f);
            const uint8_t* high = b + (affine ? 4 : 2);
            const unsigned bits = five ? (unsigned)ld32(high) : 0;
            const uint8_t* q = high + (five ? 4 : 0);
#pragma unroll
            for (int l = 0; l < 32; ++l) {
              int v = (q[l & 15] >> (l < 16 ? 0 : 4)) & 15;
              if (five) v |= ((bits >> l) & 1) << 4;
              codes[l / 4] |= v << (8 * (l & 3));
            }
          }
        }
        Wd[k][0][r] = make_float2(scale, minimum);
#pragma unroll
        for (int v = 0; v < 8; ++v) Ws[k][0][v][r] = codes[v];
      } else if constexpr (QT == 11) {
        // Q6_K: value = d * sc[16 values] * (code - 32); code - 32 is a signed
        // byte, so there is no offset term. Blocks are 2-byte aligned and are
        // copied to shared memory by consecutive lanes (coalesced; per-row
        // loads waste 7/8 of every sector). The step is half a block (4
        // groups): groups tt and tt + 2 share 32 low-nibble bytes, all four
        // share 32 bytes of high bits. One unpack item = (row, w, tt).
        static_assert(KG == 4, "a Q6_K step is half a block");
        const int half = (g0 >> 2) & 1;
        if (half == 0) {
          for (int i = tid; i < NW * BN * 105; i += 128) {
            const int h = i % 105, r = (i / 105) % BN, w = i / (105 * BN);
            const int row = min(row0 + r, nrows - 1);
            Rh[w][r][h] = reinterpret_cast<const uint16_t*>(
                base + (w ? off_b : off_a) + (long long)row * row_len +
                (long long)(g0 >> 3) * QB)[h];
          }
          __syncthreads();
        }
        for (int i = tid; i < 2 * BN * NW; i += 128) {
          const int w = i % NW, r = (i / NW) % BN, tt = i / (NW * BN);
          const uint16_t* b = &Rh[w][r][0];
          const float d = h2f_bits(b[104]);
          const uint16_t* ql = b + (64 * half + tt * 32) / 2;
          const uint16_t* qh = b + (128 + 32 * half) / 2;
          uint32_t lo[8], hi[8];
#pragma unroll
          for (int v = 0; v < 8; v++) {
            lo[v] = (uint32_t)ql[2 * v] | ((uint32_t)ql[2 * v + 1] << 16);
            hi[v] = (uint32_t)qh[2 * v] | ((uint32_t)qh[2 * v + 1] << 16);
          }
#pragma unroll
          for (int u = 0; u < 2; u++) {
            const int k = tt + 2 * u;  // group of the step
            const uint16_t sc = b[(192 + 8 * half + 2 * k) / 2];  // two int8
            Wd[k][w][r] = make_float2(d * (float)(int8_t)(sc & 0xFFu),
                                      d * (float)(int8_t)(sc >> 8));
#pragma unroll
            for (int v = 0; v < 8; v++) {
              const uint32_t code = ((lo[v] >> (4 * u)) & 0x0F0F0F0Fu) |
                                    (((hi[v] >> (2 * k)) & 0x03030303u) << 4);
              // per byte code - 32: flip bit 5, then sign-extend from it
              const uint32_t c = code ^ 0x20202020u, m = c & 0x20202020u;
              Ws[k][w][v][r] = c | (m << 1) | (m << 2);
            }
          }
        }
      } else {
        for (int i = tid; i < (KG / 2) * BN * NW; i += 128) {
          const int w = i % NW, r = (i / NW) % BN, p = i / (NW * BN);
          const int g = g0 + 2 * p, sb = g & 7;
          const int row = min(row0 + r, nrows - 1);
          const uint8_t* b = base + (w ? off_b : off_a) +
                             (long long)row * row_len +
                             (long long)(g >> 3) * QB;
          const uint4 h = *reinterpret_cast<const uint4*>(b);
          const uint32_t s[3] = {h.y, h.z, h.w};
          const float d = h2f_bits(h.x & 0xFFFFu), dmin = h2f_bits(h.x >> 16);
#pragma unroll
          for (int u = 0; u < 2; u++) {  // ggml get_scale_min_k4
            const int j = sb + u;
            int sc, mi;
            if (j < 4) {
              sc = (int)(byte_of(s, j) & 63);
              mi = (int)(byte_of(s, j + 4) & 63);
            } else {
              sc = (int)((byte_of(s, j + 4) & 0xF) |
                         ((byte_of(s, j - 4) >> 6) << 4));
              mi =
                  (int)((byte_of(s, j + 4) >> 4) | ((byte_of(s, j) >> 6) << 4));
            }
            Wd[2 * p + u][w][r] = make_float2(d * (float)sc, dmin * (float)mi);
          }
          uint32_t c[8];
          ld32b_a16(b + CODES + (sb >> 1) * 32, c);
          uint32_t hi[8];
          if (QT == 10) ld32b_a16(b + 16, hi);  // the 5th bit of every code
#pragma unroll
          for (int v = 0; v < 8; v++) {
            uint32_t lo_w = c[v] & 0x0F0F0F0Fu;
            uint32_t hi_w = (c[v] >> 4) & 0x0F0F0F0Fu;
            if (QT == 10) {
              lo_w |= ((hi[v] >> sb) & 0x01010101u) << 4;
              hi_w |= ((hi[v] >> (sb + 1)) & 0x01010101u) << 4;
            }
            Ws[2 * p][w][v][r] = lo_w;
            Ws[2 * p + 1][w][v][r] = hi_w;
          }
        }
      }
      // activations: one item = (step group, token)
      for (int i = tid; i < KG * BM; i += 128) {
        const int j = i % BM, k = i / BM;
        if (j >= nt) continue;
        const int token = DENSE ? tb + j : tok_idx[tb + j];
        const long long at = (long long)token * ngroups + g0 + k;
        if constexpr (QT < 9) {
          if (g0 + k >= ngroups) {
            Xd[k][j] = make_float2(0.f, 0.f);
#pragma unroll
            for (int v = 0; v < 8; ++v) Xs[k][j][v] = 0;
            continue;
          }
        }
        const uint4* p = reinterpret_cast<const uint4*>(xq + at * 8);
        reinterpret_cast<uint4*>(&Xs[k][j][0])[0] = p[0];
        reinterpret_cast<uint4*>(&Xs[k][j][0])[1] = p[1];
        Xd[k][j] = xsc[at];
      }
      __syncthreads();
      if (tg * TM >= nt) continue;
#pragma unroll
      for (int k = 0; k < KG; k++) {
        uint4 xa[TM], xb[TM];
        float2 xd[TM];
#pragma unroll
        for (int t = 0; t < TM; t++) {  // tokens past nt: stale, never stored
          const int j = tg * TM + t;
          xa[t] = reinterpret_cast<const uint4*>(&Xs[k][j][0])[0];
          xb[t] = reinterpret_cast<const uint4*>(&Xs[k][j][0])[1];
          xd[t] = Xd[k][j];
        }
#pragma unroll
        for (int r = 0; r < TN; r++) {
#pragma unroll
          for (int w = 0; w < NW; w++) {
            const int row = rg + 16 * r;
            uint32_t c[8];
#pragma unroll
            for (int v = 0; v < 8; v++) c[v] = Ws[k][w][v][row];
            const float2 wd = Wd[k][w][row];
#pragma unroll
            for (int t = 0; t < TM; t++) {
              int s = __dp4a((int)c[0], (int)xa[t].x, 0);
              s = __dp4a((int)c[1], (int)xa[t].y, s);
              s = __dp4a((int)c[2], (int)xa[t].z, s);
              s = __dp4a((int)c[3], (int)xa[t].w, s);
              if constexpr (QT == 11) {
                int s1 = __dp4a((int)c[4], (int)xb[t].x, 0);
                s1 = __dp4a((int)c[5], (int)xb[t].y, s1);
                s1 = __dp4a((int)c[6], (int)xb[t].z, s1);
                s1 = __dp4a((int)c[7], (int)xb[t].w, s1);
                acc[t][r][w] = fmaf(fmaf((float)s, wd.x, (float)s1 * wd.y),
                                    xd[t].x, acc[t][r][w]);
              } else {
                s = __dp4a((int)c[4], (int)xb[t].x, s);
                s = __dp4a((int)c[5], (int)xb[t].y, s);
                s = __dp4a((int)c[6], (int)xb[t].z, s);
                s = __dp4a((int)c[7], (int)xb[t].w, s);
                acc[t][r][w] = fmaf((float)s, wd.x * xd[t].x,
                                    fmaf(-wd.y, xd[t].y, acc[t][r][w]));
              }
            }
          }
        }
      }
    }
#pragma unroll
    for (int t = 0; t < TM; t++) {
      const int j = tg * TM + t;
      if (j >= nt) continue;
#pragma unroll
      for (int r = 0; r < TN; r++) {
        const int row = row0 + rg + 16 * r;
        if (row >= nrows) continue;
        const float a = acc[t][r][0];
        y[(long long)(tb + j) * nrows + row] =
            FUSED ? (a / (1.f + expf(-a))) * acc[t][r][NW - 1] : a;
      }
    }
  }
}
}  // namespace

// ids: [T, k] int32 or int64 (contiguous). Returns {uniq [n_max], starts [n_max
// + 1], tok [T*k], pos [T*k]} (int32), n_max = min(T * k, num_experts). Sizes
// depend on T only (CUDA-graph capturable).
std::vector<at::Tensor> moe_dispatch(const at::Tensor& ids,
                                     int64_t num_experts) {
  TORCH_CHECK(
      ids.is_cuda() && ids.dim() == 2 && ids.is_contiguous() &&
          (ids.scalar_type() == at::kInt || ids.scalar_type() == at::kLong),
      "ids: [T, k] int32/int64 contiguous CUDA");
  TORCH_CHECK(num_experts >= 1 && num_experts <= 4096,
              "num_experts out of range");
  const int64_t t = ids.size(0), k = ids.size(1), p = t * k;
  const int64_t n_max = std::max<int64_t>(1, std::min<int64_t>(p, num_experts));
  auto o = ids.options().dtype(at::kInt);
  auto uniq = at::empty({n_max}, o), starts = at::empty({n_max + 1}, o),
       tok = at::empty({std::max<int64_t>(p, 1)}, o),
       pos = at::empty({std::max<int64_t>(p, 1)}, o);
  const at::cuda::CUDAGuard guard(ids.device());
  const size_t smem = 3 * num_experts * sizeof(int);
  auto st = at::cuda::getCurrentCUDAStream();
  if (ids.scalar_type() == at::kInt)
    moe_dispatch_kernel<int><<<1, 1024, smem, st>>>(
        ids.data_ptr<int>(), (int)p, (int)k, (int)num_experts, (int)n_max,
        uniq.data_ptr<int>(), starts.data_ptr<int>(), tok.data_ptr<int>(),
        pos.data_ptr<int>());
  else
    moe_dispatch_kernel<int64_t><<<1, 1024, smem, st>>>(
        ids.data_ptr<int64_t>(), (int)p, (int)k, (int)num_experts, (int)n_max,
        uniq.data_ptr<int>(), starts.data_ptr<int>(), tok.data_ptr<int>(),
        pos.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {uniq, starts, tok, pos};
}

// D3-9: mapped pinned host buffer of exactly nbytes (cudaHostAlloc; torch's
// pinned caching allocator would round the request up to a power of two), freed
// with the tensor.
at::Tensor host_alloc_mapped(int64_t nbytes) {
  TORCH_CHECK(nbytes > 0, "nbytes");
  void* p = nullptr;
  TORCH_CHECK(
      cudaHostAlloc(&p, (size_t)nbytes,
                    cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess,
      "cudaHostAlloc failed");
  return torch::from_blob(
      p, {nbytes}, [](void* q) { cudaFreeHost(q); },
      torch::TensorOptions().dtype(torch::kUInt8));
}

// D3-9: device pointer of a mapped pinned host tensor (zero-copy access),
// queried once at setup.
int64_t host_device_ptr(const at::Tensor& host_pinned) {
  TORCH_CHECK(!host_pinned.is_cuda(), "host tensor expected");
  void* dp = nullptr;
  TORCH_CHECK(
      cudaHostGetDevicePointer(&dp, host_pinned.data_ptr(), 0) == cudaSuccess,
      "cudaHostGetDevicePointer failed");
  return reinterpret_cast<int64_t>(dp);
}

// D3-9: see moe_static_slots_kernel. raw = the layer's pool view (staging slots
// at negative indices within the same allocation), host_dptr = device pointer
// of the layer's host rows, eb = expert bytes (= the MMVQ expert_stride).
// Returns slots [n_max] int32 for the MMVQ kernels. Graph-capturable (no host
// reads; sizes depend on n_max only).
at::Tensor moe_static_slots(const at::Tensor& raw, int64_t eb,
                            const at::Tensor& uniq, const at::Tensor& starts,
                            const at::Tensor& slot_of, int64_t host_dptr,
                            int64_t staging0, int64_t n_staging, int64_t nchunk,
                            const c10::optional<at::Tensor>& counters) {
  TORCH_CHECK(raw.is_cuda() && raw.scalar_type() == at::kByte &&
                  uniq.scalar_type() == at::kInt &&
                  starts.scalar_type() == at::kInt &&
                  slot_of.scalar_type() == at::kInt,
              "dtypes");
  TORCH_CHECK(starts.numel() == uniq.numel() + 1 && eb > 0 && eb % 2 == 0 &&
                  staging0 < 0 && n_staging >= 1 && nchunk >= 1 &&
                  nchunk <= 1024,
              "args");
  auto slots = at::empty({uniq.numel()}, uniq.options());
  const at::cuda::CUDAGuard guard(raw.device());
  auto st = at::cuda::getCurrentCUDAStream();
  unsigned long long* cnt = nullptr;
  if (counters.has_value()) {
    TORCH_CHECK(counters->is_cuda() && counters->scalar_type() == at::kLong &&
                    counters->numel() == 2,
                "counters int64[2]");
    cnt = reinterpret_cast<unsigned long long*>(counters->data_ptr<int64_t>());
  }
  const dim3 g((unsigned)uniq.numel(), (unsigned)nchunk);
  uint8_t* r = raw.data_ptr<uint8_t>();
  const uint8_t* h = reinterpret_cast<const uint8_t*>(host_dptr);
  const bool v16 = ((eb | reinterpret_cast<intptr_t>(r) | host_dptr) & 15) == 0;
  if (v16)
    moe_static_slots_kernel<uint4>
        <<<g, 256, 0, st>>>(r, eb, uniq.data_ptr<int>(), starts.data_ptr<int>(),
                            slot_of.data_ptr<int>(), h, (int)staging0,
                            (int)n_staging, slots.data_ptr<int>(), cnt);
  else
    moe_static_slots_kernel<uint16_t>
        <<<g, 256, 0, st>>>(r, eb, uniq.data_ptr<int>(), starts.data_ptr<int>(),
                            slot_of.data_ptr<int>(), h, (int)staging0,
                            (int)n_staging, slots.data_ptr<int>(), cnt);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return slots;
}

std::vector<at::Tensor> quantize_act(const at::Tensor& x) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat &&
                  x.is_contiguous() && x.size(-1) % 32 == 0,
              "x: fp32 [R, K%32==0]");
  const long long groups = x.numel() / 32;
  auto q = at::empty(x.sizes(), x.options().dtype(at::kChar));
  auto d = at::empty({x.size(0), x.size(1) / 32}, x.options());
  const at::cuda::CUDAGuard guard(x.device());
  quant_kernel<<<(unsigned)((groups + 7) / 8), 256, 0,
                 at::cuda::getCurrentCUDAStream()>>>(
      x.data_ptr<float>(), q.data_ptr<int8_t>(), d.data_ptr<float>(),
      (int)x.size(1), groups);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q, d};
}

// qtype: 0 Q8_0, 1 IQ4_NL, 2 IQ4_XS, 3 IQ3_S, 4 IQ3_XXS, 5 Q4_0, 6 Q5_0, 7
// Q4_1, 8 Q5_1, 9 Q4_K, 10 Q5_K, 11 Q6_K. Every dispatch below lists each id it
// supports; nothing falls through. The int8-activation mmvq supports 0..4 only.
static void check_qtype_and_grid(int64_t qtype, const at::Tensor& grid) {
  TORCH_CHECK(qtype >= 0 && qtype <= 11, "unsupported qtype ", qtype);
  const int64_t need = qtype == 3   ? 512
                       : qtype == 4 ? IQ3XXS_GRID_OFFSET + 256
                                    : 0;
  TORCH_CHECK(need == 0 || (grid.is_cuda() && grid.scalar_type() == at::kInt &&
                            grid.is_contiguous() && grid.numel() >= need),
              "grid: int32 CUDA tensor with at least ", need,
              " words required for qtype ", qtype);
}
static int64_t host_row_bytes(int64_t qtype, int64_t k) {
  TORCH_CHECK(qtype >= 0 && qtype <= 11, "unsupported qtype ", qtype);
  return (k / qt_block((int)qtype)) * qt_bytes((int)qtype);
}
// act: 0 SwiGLU, 1 SiTU (beta, linear_beta). It applies to the fused gate/up
// call only.
static void check_act(int64_t act, bool fused, double beta) {
  TORCH_CHECK(act == 0 || (act == 1 && fused && beta > 0.0),
              "act must be 0, or 1 (SiTU: fused call with beta > 0); got act=",
              act, " fused=", fused, " beta=", beta);
}

// y[slot, row] for tokens grouped by staged expert (tok_start has n_experts+1
// entries; tok_idx lists token ids). fused: gate = matrix at off_a, up = off_b,
// y = silu(gate.x) * (up.x); else y = (matrix at off_a).x
void mmvq(const at::Tensor& raw, int64_t qtype, int64_t expert_stride,
          int64_t off_a, int64_t off_b, bool fused, const at::Tensor& x_q,
          const at::Tensor& x_d, int64_t nrows, const at::Tensor& tok_idx,
          const at::Tensor& tok_start, at::Tensor& y, const at::Tensor& grid,
          int64_t nt, const c10::optional<at::Tensor>& slots_opt) {
  TORCH_CHECK(raw.is_cuda() && x_q.is_cuda() && y.is_cuda(),
              "CUDA tensors required");
  check_qtype_and_grid(qtype, grid);
  const int64_t k = x_q.size(1);
  TORCH_CHECK(k % qt_block((int)qtype) == 0,
              "k not a multiple of the block size");
  const int64_t n_experts = tok_start.numel() - 1;
  TORCH_CHECK(
      y.numel() >= tok_idx.numel() * nrows && y.scalar_type() == at::kFloat,
      "y too small / not fp32");
  TORCH_CHECK(tok_start.numel() >= 1,
              "tok_start must hold n_experts + 1 offsets");
  // no expert or no token: nothing to compute (a 0-sized grid would fail)
  if (n_experts == 0 || tok_idx.numel() == 0) return;
  const int64_t rb = host_row_bytes(qtype, k);
  const int* slots = nullptr;
  if (slots_opt.has_value()) {  // cache mode: expert e lives at slot slots[e];
                                // caller guarantees max slot fits raw
    TORCH_CHECK(slots_opt->is_cuda() && slots_opt->scalar_type() == at::kInt &&
                    slots_opt->numel() == n_experts,
                "slots must be int32 [n_experts] on CUDA");
    slots = slots_opt->data_ptr<int>();
  } else {
    TORCH_CHECK((n_experts - 1) * expert_stride +
                        std::max(off_a, fused ? off_b : off_a) + nrows * rb <=
                    raw.numel(),
                "raw too small");
  }
  const at::cuda::CUDAGuard guard(raw.device());
  dim3 g((unsigned)((nrows + 3) / 4), (unsigned)n_experts);
  auto st = at::cuda::getCurrentCUDAStream();
#define RUN(QT, NT, F)                                                         \
  mmvq_kernel<QT, NT, F><<<g, 128, 0, st>>>(                                   \
      raw.data_ptr<uint8_t>(), expert_stride, off_a, off_b,                    \
      x_q.data_ptr<int8_t>(), x_d.data_ptr<float>(), (int)k, (int)nrows,       \
      tok_idx.data_ptr<int>(), tok_start.data_ptr<int>(), y.data_ptr<float>(), \
      reinterpret_cast<const uint32_t*>(grid.data_ptr()), slots)
#define BY_NT(QT, F) \
  switch (nt) {      \
    case 1:          \
      RUN(QT, 1, F); \
      break;         \
    case 2:          \
      RUN(QT, 2, F); \
      break;         \
    case 4:          \
      RUN(QT, 4, F); \
      break;         \
    default:         \
      RUN(QT, 8, F); \
  }
#define BY_QT(F)                                                    \
  switch (qtype) {                                                  \
    case 0:                                                         \
      BY_NT(0, F);                                                  \
      break;                                                        \
    case 1:                                                         \
      BY_NT(1, F);                                                  \
      break;                                                        \
    case 2:                                                         \
      BY_NT(2, F);                                                  \
      break;                                                        \
    case 3:                                                         \
      BY_NT(3, F);                                                  \
      break;                                                        \
    case 4:                                                         \
      BY_NT(4, F);                                                  \
      break;                                                        \
    default:                                                        \
      TORCH_CHECK(false, "qtype ", qtype,                           \
                  " has no int8-activation kernel (use mmvq_f32)"); \
  }
  if (fused) {
    BY_QT(true)
  } else {
    BY_QT(false)
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// fp32-activation variant of mmvq: x is fp32 [R, K] (no quantization);
// everything else as above.
// PASCAL_GGUF_MMVQ_KQ=0 routes K-quant experts back to mmvq_f32_kernel (A/B and
// bit-identity tests); read per call so a test can toggle it in-process.
static bool kq_enabled() {
  const char* v = std::getenv("PASCAL_GGUF_MMVQ_KQ");
  return v == nullptr || std::string(v) != "0";
}

// Shared-memory staged K-quant decode, per quant type. PASCAL_GGUF_MMVQ_SMEM
// lists the qtype ids that use it (default "11": Q6_K); "" disables it.
static bool smem_qt_enabled(int64_t qtype) {
  const char* v = std::getenv("PASCAL_GGUF_MMVQ_SMEM");
  const std::string ids = v == nullptr ? std::string("11") : std::string(v);
  const std::string id = std::to_string(qtype);
  size_t p = 0;
  while (p <= ids.size()) {
    const size_t q = ids.find(',', p);
    if (ids.substr(p, q == std::string::npos ? std::string::npos : q - p) == id)
      return true;
    if (q == std::string::npos) break;
    p = q + 1;
  }
  return false;
}

// PASCAL_GGUF_EXPERT_GEMM=1: tiled (prefill) K-quant expert calls use the
// register-tiled GEMM (not bit-identical to the mmvq kernels; see the kernel).
// DP4A applies to calls of at least this many tokens on sm_61.
// PROVISIONAL, not tuned: the cut-off was chosen by judgement (below ~8 tokens
// there is nothing to gain). In the fully resident setup the engine only
// reaches this entry point from expert_store.DEVICE_TILED_T (256) tokens, which
// is the effective threshold there. To be set from measurements.
constexpr int64_t DP4A_MIN_TOKENS = 64;
// Q6_K (more weight bytes, two scales per group) only breaks even below this.
constexpr int64_t DP4A_MIN_TOKENS_Q6K = 256;

static bool expert_dp4a_enabled() {
  const char* v = std::getenv("PASCAL_GGUF_EXPERT_DP4A");
  return v != nullptr && std::string(v) == "1";
}

// Runs the DP4A kernel when it applies; false = the caller takes its fp32 path.
static bool try_expert_dp4a(const at::Tensor& raw, int64_t qtype,
                            int64_t expert_stride, int64_t off_a, int64_t off_b,
                            bool fused, const at::Tensor& x, int64_t nrows,
                            const at::Tensor& tok_idx,
                            const at::Tensor& tok_start, at::Tensor& y,
                            const int* slots, int64_t rb) {
  const int64_t k = x.size(1), tokens = x.size(0);
  if (!expert_dp4a_enabled() || qtype < 9 || qtype > 11 ||
      tokens < (qtype == 11 ? DP4A_MIN_TOKENS_Q6K : DP4A_MIN_TOKENS) ||
      k % 256 != 0)
    return false;
  const uintptr_t base = reinterpret_cast<uintptr_t>(raw.data_ptr());
  // Q4_K / Q5_K blocks are read with 16-byte loads, Q6_K blocks at 2 bytes
  const int64_t al = qtype == 11 ? 2 : 16;
  if ((base + off_a) % al || (fused && off_b % al) || expert_stride % al ||
      rb % al)
    return false;
  int major = 0, minor = 0;
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                         raw.device().index());
  cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor,
                         raw.device().index());
  if (major != 6 || minor != 1) return false;
  auto st = at::cuda::getCurrentCUDAStream();
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  cudaStreamIsCapturing(st,
                        &capture);  // the scratch buffers need an eager call
  if (capture != cudaStreamCaptureStatusNone) return false;
  const int64_t groups = k / 32, n = tokens * groups;
  at::Tensor xq = at::empty({n, 8}, x.options().dtype(at::kInt));
  at::Tensor sc = at::empty({n, 2}, x.options().dtype(at::kFloat));
  quantize_q8s_kernel<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(
      x.data_ptr<float>(), reinterpret_cast<uint32_t*>(xq.data_ptr<int>()),
      reinterpret_cast<float2*>(sc.data_ptr<float>()), n);
  const dim3 grid((unsigned)((nrows + DP_BN - 1) / DP_BN),
                  (unsigned)(tok_start.numel() - 1));
#define RUN_DP(QT, F)                                                     \
  moe_dp4a_kq_kernel<QT, F><<<grid, 128, 0, st>>>(                        \
      raw.data_ptr<uint8_t>(), expert_stride, off_a, off_b,               \
      reinterpret_cast<const uint32_t*>(xq.data_ptr<int>()),              \
      reinterpret_cast<const float2*>(sc.data_ptr<float>()), (int)groups, \
      (int)nrows, tok_idx.data_ptr<int>(), tok_start.data_ptr<int>(),     \
      y.data_ptr<float>(), slots)
#define PICK_DP(QT)    \
  if (fused) {         \
    RUN_DP(QT, true);  \
  } else {             \
    RUN_DP(QT, false); \
  }
  if (qtype == 9) {
    PICK_DP(9)
  } else if (qtype == 10) {
    PICK_DP(10)
  } else {
    PICK_DP(11)
  }
#undef PICK_DP
#undef RUN_DP
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return true;
}

static bool expert_gemm_enabled() {
  const char* v = std::getenv("PASCAL_GGUF_EXPERT_GEMM");
  return v != nullptr && std::string(v) == "1";
}

void mmvq_f32(const at::Tensor& raw, int64_t qtype, int64_t expert_stride,
              int64_t off_a, int64_t off_b, bool fused, const at::Tensor& x,
              int64_t nrows, const at::Tensor& tok_idx,
              const at::Tensor& tok_start, at::Tensor& y,
              const at::Tensor& grid, int64_t nt,
              const c10::optional<at::Tensor>& slots_opt, int64_t act,
              double act_beta, double act_linear_beta) {
  TORCH_CHECK(raw.is_cuda() && x.is_cuda() && y.is_cuda(),
              "CUDA tensors required");
  check_act(act, fused, act_beta);
  TORCH_CHECK(
      x.scalar_type() == at::kFloat && x.is_contiguous() && x.dim() == 2,
      "x must be contiguous fp32 [R, K]");
  check_qtype_and_grid(qtype, grid);
  const int64_t k = x.size(1);
  TORCH_CHECK(k % qt_block((int)qtype) == 0,
              "k not a multiple of the block size");
  const int64_t n_experts = tok_start.numel() - 1;
  TORCH_CHECK(
      y.numel() >= tok_idx.numel() * nrows && y.scalar_type() == at::kFloat,
      "y too small / not fp32");
  TORCH_CHECK(tok_start.numel() >= 1,
              "tok_start must hold n_experts + 1 offsets");
  // no expert or no token: nothing to compute (a 0-sized grid would fail)
  if (n_experts == 0 || tok_idx.numel() == 0) return;
  const int64_t rb = host_row_bytes(qtype, k);
  const int* slots = nullptr;
  if (slots_opt.has_value()) {
    TORCH_CHECK(slots_opt->is_cuda() && slots_opt->scalar_type() == at::kInt &&
                    slots_opt->numel() == n_experts,
                "slots must be int32 [n_experts] on CUDA");
    slots = slots_opt->data_ptr<int>();
  } else {
    TORCH_CHECK((n_experts - 1) * expert_stride +
                        std::max(off_a, fused ? off_b : off_a) + nrows * rb <=
                    raw.numel(),
                "raw too small");
  }
  const at::cuda::CUDAGuard guard(raw.device());
  auto st = at::cuda::getCurrentCUDAStream();
  if (act == 0 && qtype >= 9 && qtype <= 11 && smem_qt_enabled(qtype)) {
    const int lpr = k / 32 <= 16 ? 16 : 32;
    const int rpw = 32 / lpr;
    const int nm = fused ? 2 : 1;
    const long long rbq = qtype == 9    ? row_bytes<9>((int)k)
                          : qtype == 10 ? row_bytes<10>((int)k)
                                        : row_bytes<11>((int)k);
    const size_t smem = (size_t)4 * nm * rpw * rbq;
    const uintptr_t base = reinterpret_cast<uintptr_t>(raw.data_ptr());
    const int64_t al = qtype == 11 ? 2 : 16;
    if (smem <= 48 * 1024 && (base + off_a) % al == 0 &&
        (!fused || (base + off_b) % al == 0) && expert_stride % al == 0) {
      dim3 gq((unsigned)((nrows + 4 * rpw - 1) / (4 * rpw)),
              (unsigned)n_experts);
#define RUNQS(QT, NT, F, L)                                             \
  mmvq_f32_kq_smem_kernel<QT, NT, F, L><<<gq, 128, smem, st>>>(         \
      raw.data_ptr<uint8_t>(), expert_stride, off_a, off_b,             \
      x.data_ptr<float>(), (int)k, (int)nrows, tok_idx.data_ptr<int>(), \
      tok_start.data_ptr<int>(), y.data_ptr<float>(), slots)
#define QS_NT(QT, F, L)   \
  switch (nt) {           \
    case 1:               \
      RUNQS(QT, 1, F, L); \
      break;              \
    case 2:               \
      RUNQS(QT, 2, F, L); \
      break;              \
    case 4:               \
      RUNQS(QT, 4, F, L); \
      break;              \
    default:              \
      RUNQS(QT, 8, F, L); \
  }
#define QS_L(QT, F)  \
  if (lpr == 16) {   \
    QS_NT(QT, F, 16) \
  } else {           \
    QS_NT(QT, F, 32) \
  }
#define QS_F(QT)    \
  if (fused) {      \
    QS_L(QT, true)  \
  } else {          \
    QS_L(QT, false) \
  }
      if (qtype == 9) {
        QS_F(9)
      } else if (qtype == 10) {
        QS_F(10)
      } else {
        QS_F(11)
      }
#undef QS_F
#undef QS_L
#undef QS_NT
#undef RUNQS
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
  }
  // Reached by Q6_K only when the shared-memory kernel above is disabled or
  // misaligned: at one token per expert it then stays on mmvq_f32_kernel (its
  // lanes re-read shared ql/qh bytes, so vector loads measured 0.92-0.97x
  // there; 1.1-1.2x at 2+ tokens per expert). The shared-memory kernel measured
  // 1.8-1.9x (1 token) and 1.1-1.5x (2-13 tokens) over these on Qwen4 Q6_K
  // down experts; for Q4_K / Q5_K it was within 0.91-1.17x of the vector-load
  // kernel, so they keep it by default.
  if (act == 0 && qtype >= 9 && qtype <= 11 && !(qtype == 11 && nt <= 1) &&
      kq_enabled()) {
    // Vector-load K-quant kernel (bit-identical); needs 16-byte-aligned rows
    // for Q4_K / Q5_K and 2-byte-aligned rows for Q6_K.
    const uintptr_t base = reinterpret_cast<uintptr_t>(raw.data_ptr());
    const int64_t al = qtype == 11 ? 2 : 16;
    const bool aligned = (base + off_a) % al == 0 &&
                         (!fused || (base + off_b) % al == 0) &&
                         expert_stride % al == 0 && rb % al == 0;
    if (aligned) {
      const int lpr = k / 32 <= 16 ? 16 : 32;
      const int rows_per_block = 4 * (32 / lpr);
      dim3 gk((unsigned)((nrows + rows_per_block - 1) / rows_per_block),
              (unsigned)n_experts);
#define RUNKQ(QT, NT, F, L)                                             \
  mmvq_f32_kq_kernel<QT, NT, F, L><<<gk, 128, 0, st>>>(                 \
      raw.data_ptr<uint8_t>(), expert_stride, off_a, off_b,             \
      x.data_ptr<float>(), (int)k, (int)nrows, tok_idx.data_ptr<int>(), \
      tok_start.data_ptr<int>(), y.data_ptr<float>(), slots)
#define KQ_NT(QT, F, L)   \
  switch (nt) {           \
    case 1:               \
      RUNKQ(QT, 1, F, L); \
      break;              \
    case 2:               \
      RUNKQ(QT, 2, F, L); \
      break;              \
    case 4:               \
      RUNKQ(QT, 4, F, L); \
      break;              \
    default:              \
      RUNKQ(QT, 8, F, L); \
  }
#define KQ_L(QT, F)  \
  if (lpr == 16) {   \
    KQ_NT(QT, F, 16) \
  } else {           \
    KQ_NT(QT, F, 32) \
  }
#define KQ_F(QT)    \
  if (fused) {      \
    KQ_L(QT, true)  \
  } else {          \
    KQ_L(QT, false) \
  }
      if (qtype == 9) {
        KQ_F(9)
      } else if (qtype == 10) {
        KQ_F(10)
      } else {
        KQ_F(11)
      }
#undef KQ_F
#undef KQ_L
#undef KQ_NT
#undef RUNKQ
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
  }
  dim3 g((unsigned)((nrows + 3) / 4), (unsigned)n_experts);
#define RUNF(QT, NT, F, A)                                              \
  mmvq_f32_kernel<QT, NT, F, A><<<g, 128, 0, st>>>(                     \
      raw.data_ptr<uint8_t>(), expert_stride, off_a, off_b,             \
      x.data_ptr<float>(), (int)k, (int)nrows, tok_idx.data_ptr<int>(), \
      tok_start.data_ptr<int>(), y.data_ptr<float>(),                   \
      reinterpret_cast<const uint32_t*>(grid.data_ptr()), slots,        \
      (float)act_beta, (float)act_linear_beta)
#define BY_NTF(QT, F, A) \
  switch (nt) {          \
    case 1:              \
      RUNF(QT, 1, F, A); \
      break;             \
    case 2:              \
      RUNF(QT, 2, F, A); \
      break;             \
    case 4:              \
      RUNF(QT, 4, F, A); \
      break;             \
    default:             \
      RUNF(QT, 8, F, A); \
  }
#define BY_QTF(F, A)                                   \
  switch (qtype) {                                     \
    case 0:                                            \
      BY_NTF(0, F, A);                                 \
      break;                                           \
    case 1:                                            \
      BY_NTF(1, F, A);                                 \
      break;                                           \
    case 2:                                            \
      BY_NTF(2, F, A);                                 \
      break;                                           \
    case 3:                                            \
      BY_NTF(3, F, A);                                 \
      break;                                           \
    case 4:                                            \
      BY_NTF(4, F, A);                                 \
      break;                                           \
    case 5:                                            \
      BY_NTF(5, F, A);                                 \
      break;                                           \
    case 6:                                            \
      BY_NTF(6, F, A);                                 \
      break;                                           \
    case 7:                                            \
      BY_NTF(7, F, A);                                 \
      break;                                           \
    case 8:                                            \
      BY_NTF(8, F, A);                                 \
      break;                                           \
    case 9:                                            \
      BY_NTF(9, F, A);                                 \
      break;                                           \
    case 10:                                           \
      BY_NTF(10, F, A);                                \
      break;                                           \
    case 11:                                           \
      BY_NTF(11, F, A);                                \
      break;                                           \
    default:                                           \
      TORCH_CHECK(false, "unsupported qtype ", qtype); \
  }
  if (fused && act == 1) {
    BY_QTF(true, 1)
  } else if (fused) {
    BY_QTF(true, 0)
  } else {
    BY_QTF(false, 0)
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// D3-7: same contract as mmvq_f32 (no nt): tiled kernel, bit-identical outputs;
// for calls with many tokens per expert.
void mmvq_f32_tiled(const at::Tensor& raw, int64_t qtype, int64_t expert_stride,
                    int64_t off_a, int64_t off_b, bool fused,
                    const at::Tensor& x, int64_t nrows,
                    const at::Tensor& tok_idx, const at::Tensor& tok_start,
                    at::Tensor& y, const at::Tensor& grid,
                    const c10::optional<at::Tensor>& slots_opt, int64_t act,
                    double act_beta, double act_linear_beta) {
  TORCH_CHECK(raw.is_cuda() && x.is_cuda() && y.is_cuda(),
              "CUDA tensors required");
  check_act(act, fused, act_beta);
  TORCH_CHECK(
      x.scalar_type() == at::kFloat && x.is_contiguous() && x.dim() == 2,
      "x must be contiguous fp32 [R, K]");
  check_qtype_and_grid(qtype, grid);
  const int64_t k = x.size(1);
  TORCH_CHECK(k % qt_block((int)qtype) == 0,
              "k not a multiple of the block size");
  const int64_t n_experts = tok_start.numel() - 1;
  TORCH_CHECK(
      y.numel() >= tok_idx.numel() * nrows && y.scalar_type() == at::kFloat,
      "y too small / not fp32");
  const int64_t rb = host_row_bytes(qtype, k);
  const int* slots = nullptr;
  if (slots_opt.has_value()) {
    TORCH_CHECK(slots_opt->is_cuda() && slots_opt->scalar_type() == at::kInt &&
                    slots_opt->numel() == n_experts,
                "slots must be int32 [n_experts] on CUDA");
    slots = slots_opt->data_ptr<int>();
  } else {
    TORCH_CHECK((n_experts - 1) * expert_stride +
                        std::max(off_a, fused ? off_b : off_a) + nrows * rb <=
                    raw.numel(),
                "raw too small");
  }
  if (n_experts <= 0 || tok_idx.numel() == 0) return;
  const at::cuda::CUDAGuard guard(raw.device());
  if (act == 0 &&
      try_expert_dp4a(raw, qtype, expert_stride, off_a, off_b, fused, x, nrows,
                      tok_idx, tok_start, y, slots, rb))
    return;
  if (act == 0 && (qtype == 9 || qtype == 10) && expert_gemm_enabled() &&
      k % 32 == 0 && tok_idx.numel() >= 24 * std::max<int64_t>(n_experts, 1)) {
    const uintptr_t base = reinterpret_cast<uintptr_t>(raw.data_ptr());
    const int64_t al = qtype == 11 ? 2 : 16;
    if ((base + off_a) % al == 0 && (!fused || (base + off_b) % al == 0) &&
        expert_stride % al == 0 && rb % al == 0) {
      // tokens per expert on average decides the token tile (Q6_K and fewer
      // than 24 tokens per expert measured faster on the tiled kernel)
      const int64_t avg = tok_idx.numel() / std::max<int64_t>(n_experts, 1);
      dim3 gg((unsigned)((nrows + 63) / 64), (unsigned)n_experts);
      auto stg = at::cuda::getCurrentCUDAStream();
#define RUNG(QT, F, BM_)                                                \
  moe_gemm_f32_kq_kernel<QT, F, BM_><<<gg, 128, 0, stg>>>(              \
      raw.data_ptr<uint8_t>(), expert_stride, off_a, off_b,             \
      x.data_ptr<float>(), (int)k, (int)nrows, tok_idx.data_ptr<int>(), \
      tok_start.data_ptr<int>(), y.data_ptr<float>(), slots)
#define G_BM(QT, F)  \
  if (avg >= 48) {   \
    RUNG(QT, F, 64); \
  } else {           \
    RUNG(QT, F, 32); \
  }
#define G_QT(QT)         \
  if (fused) {           \
    G_BM(QT, true)       \
  } else {               \
    RUNG(QT, false, 32); \
  }
      if (qtype == 9) {
        G_QT(9)
      } else {
        G_QT(10)
      }
#undef G_QT
#undef G_BM
#undef RUNG
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
  }
  if (act == 0 && qtype >= 9 && qtype <= 11 && kq_enabled() &&
      (!fused || k > 1024)) {
    // K-quant tiled variant (bit-identical): vector-load decode; one-chunk
    // matrices decode once per expert; K <= 512 uses both half-warps.
    const uintptr_t base = reinterpret_cast<uintptr_t>(raw.data_ptr());
    const int64_t al = qtype == 11 ? 2 : 16;
    if ((base + off_a) % al == 0 && (!fused || (base + off_b) % al == 0) &&
        expert_stride % al == 0 && rb % al == 0) {
      const int lpr = (!fused && k <= 512) ? 16 : 32;
      const bool hoist = !fused && k <= 1024;
      const int rows_cfg = 16;  // 8 rows (2 blocks/SM) measured no faster
      const int r = rows_cfg * (32 / lpr);
      const int rpb = fused ? r : 2 * r;
      dim3 gk((unsigned)((nrows + rpb - 1) / rpb), (unsigned)n_experts);
      auto stk = at::cuda::getCurrentCUDAStream();
#define RUNTK2(QT, F, P, L, H, RW)                                       \
  mmvq_f32_tiled_kq_kernel<QT, F, P, L, H, RW><<<gk, 32 * RW, 0, stk>>>( \
      raw.data_ptr<uint8_t>(), expert_stride, off_a, off_b,              \
      x.data_ptr<float>(), (int)k, (int)nrows, tok_idx.data_ptr<int>(),  \
      tok_start.data_ptr<int>(), y.data_ptr<float>(), slots)
#define RUNTK(QT, F, P, L, H)   \
  if (rows_cfg == 8) {          \
    RUNTK2(QT, F, P, L, H, 8);  \
  } else {                      \
    RUNTK2(QT, F, P, L, H, 16); \
  }
#define TK_QT(QT)                      \
  if (fused) {                         \
    RUNTK(QT, true, false, 32, false); \
  } else if (lpr == 16) {              \
    RUNTK(QT, false, true, 16, true);  \
  } else if (hoist) {                  \
    RUNTK(QT, false, true, 32, true);  \
  } else {                             \
    RUNTK(QT, false, true, 32, false); \
  }
      if (qtype == 9) {
        TK_QT(9)
      } else if (qtype == 10) {
        TK_QT(10)
      } else {
        TK_QT(11)
      }
#undef TK_QT
#undef RUNTK
#undef RUNTK2
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
  }
  const int rows_per_block = fused ? TL_ROWS : 2 * TL_ROWS;
  dim3 g((unsigned)((nrows + rows_per_block - 1) / rows_per_block),
         (unsigned)n_experts);
  auto st = at::cuda::getCurrentCUDAStream();
#define RUNT(QT, F, A)                                                  \
  mmvq_f32_tiled_kernel<QT, F, !F, A><<<g, 32 * TL_ROWS, 0, st>>>(      \
      raw.data_ptr<uint8_t>(), expert_stride, off_a, off_b,             \
      x.data_ptr<float>(), (int)k, (int)nrows, tok_idx.data_ptr<int>(), \
      tok_start.data_ptr<int>(), y.data_ptr<float>(),                   \
      reinterpret_cast<const uint32_t*>(grid.data_ptr()), slots,        \
      (float)act_beta, (float)act_linear_beta)
#define BY_QTT(F, A)                                   \
  switch (qtype) {                                     \
    case 0:                                            \
      RUNT(0, F, A);                                   \
      break;                                           \
    case 1:                                            \
      RUNT(1, F, A);                                   \
      break;                                           \
    case 2:                                            \
      RUNT(2, F, A);                                   \
      break;                                           \
    case 3:                                            \
      RUNT(3, F, A);                                   \
      break;                                           \
    case 4:                                            \
      RUNT(4, F, A);                                   \
      break;                                           \
    case 5:                                            \
      RUNT(5, F, A);                                   \
      break;                                           \
    case 6:                                            \
      RUNT(6, F, A);                                   \
      break;                                           \
    case 7:                                            \
      RUNT(7, F, A);                                   \
      break;                                           \
    case 8:                                            \
      RUNT(8, F, A);                                   \
      break;                                           \
    case 9:                                            \
      RUNT(9, F, A);                                   \
      break;                                           \
    case 10:                                           \
      RUNT(10, F, A);                                  \
      break;                                           \
    case 11:                                           \
      RUNT(11, F, A);                                  \
      break;                                           \
    default:                                           \
      TORCH_CHECK(false, "unsupported qtype ", qtype); \
  }
  if (fused && act == 1) {
    BY_QTT(true, 1)
  } else if (fused) {
    BY_QTT(true, 0)
  } else {
    BY_QTT(false, 0)
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// D3-7 lever 3: same contract as mmvq_f32 (nt in {1, 2, 4}): smem-staged
// variant for few tokens per expert.
void mmvq_f32_smallt(const at::Tensor& raw, int64_t qtype,
                     int64_t expert_stride, int64_t off_a, int64_t off_b,
                     bool fused, const at::Tensor& x, int64_t nrows,
                     const at::Tensor& tok_idx, const at::Tensor& tok_start,
                     at::Tensor& y, const at::Tensor& grid, int64_t nt,
                     const c10::optional<at::Tensor>& slots_opt, int64_t act,
                     double act_beta, double act_linear_beta) {
  TORCH_CHECK(raw.is_cuda() && x.is_cuda() && y.is_cuda(),
              "CUDA tensors required");
  check_act(act, fused, act_beta);
  TORCH_CHECK(
      x.scalar_type() == at::kFloat && x.is_contiguous() && x.dim() == 2,
      "x must be contiguous fp32 [R, K]");
  check_qtype_and_grid(qtype, grid);
  TORCH_CHECK(nt == 1 || nt == 2 || nt == 4, "nt must be 1, 2 or 4");
  const int64_t k = x.size(1);
  TORCH_CHECK(k % qt_block((int)qtype) == 0,
              "k not a multiple of the block size");
  const int64_t smem = nt * (k / 32) * SD_PAD * 4;
  TORCH_CHECK(smem <= 46 * 1024, "activation tile too large for shared memory");
  const int64_t n_experts = tok_start.numel() - 1;
  TORCH_CHECK(
      y.numel() >= tok_idx.numel() * nrows && y.scalar_type() == at::kFloat,
      "y too small / not fp32");
  TORCH_CHECK(tok_start.numel() >= 1,
              "tok_start must hold n_experts + 1 offsets");
  // no expert or no token: nothing to compute (a 0-sized grid would fail)
  if (n_experts == 0 || tok_idx.numel() == 0) return;
  const int64_t rb = host_row_bytes(qtype, k);
  const int* slots = nullptr;
  if (slots_opt.has_value()) {
    TORCH_CHECK(slots_opt->is_cuda() && slots_opt->scalar_type() == at::kInt &&
                    slots_opt->numel() == n_experts,
                "slots must be int32 [n_experts] on CUDA");
    slots = slots_opt->data_ptr<int>();
  } else {
    TORCH_CHECK((n_experts - 1) * expert_stride +
                        std::max(off_a, fused ? off_b : off_a) + nrows * rb <=
                    raw.numel(),
                "raw too small");
  }
  if (n_experts <= 0 || tok_idx.numel() == 0) return;
  const at::cuda::CUDAGuard guard(raw.device());
  const int rows_per_block = fused ? SD_ROWS : 2 * SD_ROWS;
  dim3 g((unsigned)((nrows + rows_per_block - 1) / rows_per_block),
         (unsigned)n_experts);
  auto st = at::cuda::getCurrentCUDAStream();
#define RUNS(QT, F, N, A)                                                 \
  mmvq_f32_smallt_kernel<QT, F, !F, N, A><<<g, 32 * SD_ROWS, smem, st>>>( \
      raw.data_ptr<uint8_t>(), expert_stride, off_a, off_b,               \
      x.data_ptr<float>(), (int)k, (int)nrows, tok_idx.data_ptr<int>(),   \
      tok_start.data_ptr<int>(), y.data_ptr<float>(),                     \
      reinterpret_cast<const uint32_t*>(grid.data_ptr()), slots,          \
      (float)act_beta, (float)act_linear_beta)
#define BY_NTS(QT, F, A) \
  switch (nt) {          \
    case 1:              \
      RUNS(QT, F, 1, A); \
      break;             \
    case 2:              \
      RUNS(QT, F, 2, A); \
      break;             \
    default:             \
      RUNS(QT, F, 4, A); \
  }
#define BY_QTS(F, A)                                   \
  switch (qtype) {                                     \
    case 0:                                            \
      BY_NTS(0, F, A);                                 \
      break;                                           \
    case 1:                                            \
      BY_NTS(1, F, A);                                 \
      break;                                           \
    case 2:                                            \
      BY_NTS(2, F, A);                                 \
      break;                                           \
    case 3:                                            \
      BY_NTS(3, F, A);                                 \
      break;                                           \
    case 4:                                            \
      BY_NTS(4, F, A);                                 \
      break;                                           \
    case 5:                                            \
      BY_NTS(5, F, A);                                 \
      break;                                           \
    case 6:                                            \
      BY_NTS(6, F, A);                                 \
      break;                                           \
    case 7:                                            \
      BY_NTS(7, F, A);                                 \
      break;                                           \
    case 8:                                            \
      BY_NTS(8, F, A);                                 \
      break;                                           \
    case 9:                                            \
      BY_NTS(9, F, A);                                 \
      break;                                           \
    case 10:                                           \
      BY_NTS(10, F, A);                                \
      break;                                           \
    case 11:                                           \
      BY_NTS(11, F, A);                                \
      break;                                           \
    default:                                           \
      TORCH_CHECK(false, "unsupported qtype ", qtype); \
  }
  if (fused && act == 1) {
    BY_QTS(true, 1)
  } else if (fused) {
    BY_QTS(true, 0)
  } else {
    BY_QTS(false, 0)
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Reuse the compact block decoders, Q8 activation conversion and DP4A
// accumulator for a dense matrix. Raw rows retain their GGUF representation.
at::Tensor dense_dp4a(const at::Tensor& raw, int64_t qtype,
                      const at::Tensor& x, const at::Tensor& table) {
  TORCH_CHECK(x.is_cuda() && raw.device() == x.device() &&
              table.device() == x.device(), "expected one CUDA device");
  TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kFloat &&
              x.is_contiguous() && (uintptr_t)x.data_ptr() % 16 == 0,
              "x must be contiguous aligned fp32 [M, K]");
  TORCH_CHECK(raw.dim() == 2 && raw.scalar_type() == at::kByte &&
              raw.is_contiguous() && (uintptr_t)raw.data_ptr() % 16 == 0,
              "weights must be aligned uint8 [N, row_bytes]");
  check_qtype_and_grid(qtype, table);
  const int64_t m = x.size(0), k = x.size(1), n = raw.size(0);
  TORCH_CHECK(k > 0 && k <= INT_MAX && k % qt_block(qtype) == 0 &&
              raw.size(1) == host_row_bytes(qtype, k), "invalid GGUF row length");
  TORCH_CHECK(m <= 65535 * DP_BM && n <= INT_MAX && x.numel() <= INT_MAX,
              "matrix too large");
  const at::cuda::CUDAGuard guard(x.device());
  auto out = at::empty({m, n}, x.options());
  if (m == 0 || n == 0) return out;
  const auto st = c10::cuda::getCurrentCUDAStream();
  const int groups = k / 32, count = m * groups;
  auto q = at::empty({count, 8}, x.options().dtype(at::kInt));
  auto sc = at::empty({count, 2}, x.options());
  quantize_q8s_kernel<<<(count + 255) / 256, 256, 0, st>>>(
      x.data_ptr<float>(), reinterpret_cast<uint32_t*>(q.data_ptr<int>()),
      reinterpret_cast<float2*>(sc.data_ptr<float>()), count);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  const dim3 blocks((n + DP_BN - 1) / DP_BN, (m + DP_BM - 1) / DP_BM);
  const auto* lut = reinterpret_cast<const uint32_t*>(table.data_ptr<int>()) +
                    (qtype == 4 ? IQ3XXS_GRID_OFFSET : 0);
#define DENSE_GGUF(QT)                                                       \
  moe_dp4a_kq_kernel<QT, false, true><<<blocks, 128, 0, st>>>(               \
      raw.data_ptr<uint8_t>(), 0, 0, 0,                                      \
      reinterpret_cast<const uint32_t*>(q.data_ptr<int>()),                  \
      reinterpret_cast<const float2*>(sc.data_ptr<float>()), groups, n,      \
      nullptr, nullptr, out.data_ptr<float>(), nullptr, lut, m)
  switch (qtype) {
    case 0: DENSE_GGUF(0); break;
    case 1: DENSE_GGUF(1); break;
    case 2: DENSE_GGUF(2); break;
    case 3: DENSE_GGUF(3); break;
    case 4: DENSE_GGUF(4); break;
    case 5: DENSE_GGUF(5); break;
    case 6: DENSE_GGUF(6); break;
    case 7: DENSE_GGUF(7); break;
    case 8: DENSE_GGUF(8); break;
    case 9: DENSE_GGUF(9); break;
    case 10: DENSE_GGUF(10); break;
    case 11: DENSE_GGUF(11); break;
    default: TORCH_CHECK(false, "unsupported dense GGUF type");
  }
#undef DENSE_GGUF
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("dense_dp4a", &dense_dp4a);
  m.def("quantize_act", &quantize_act);
  m.def("mmvq", &mmvq);
  m.def("mmvq_f32", &mmvq_f32, pybind11::arg("raw"), pybind11::arg("qtype"),
        pybind11::arg("expert_stride"), pybind11::arg("off_a"),
        pybind11::arg("off_b"), pybind11::arg("fused"), pybind11::arg("x"),
        pybind11::arg("nrows"), pybind11::arg("tok_idx"),
        pybind11::arg("tok_start"), pybind11::arg("y"), pybind11::arg("grid"),
        pybind11::arg("nt"), pybind11::arg("slots"), pybind11::arg("act") = 0,
        pybind11::arg("act_beta") = 0.0,
        pybind11::arg("act_linear_beta") = -1.0);
  m.def("mmvq_f32_tiled", &mmvq_f32_tiled, pybind11::arg("raw"),
        pybind11::arg("qtype"), pybind11::arg("expert_stride"),
        pybind11::arg("off_a"), pybind11::arg("off_b"), pybind11::arg("fused"),
        pybind11::arg("x"), pybind11::arg("nrows"), pybind11::arg("tok_idx"),
        pybind11::arg("tok_start"), pybind11::arg("y"), pybind11::arg("grid"),
        pybind11::arg("slots"), pybind11::arg("act") = 0,
        pybind11::arg("act_beta") = 0.0,
        pybind11::arg("act_linear_beta") = -1.0);
  m.def("mmvq_f32_smallt", &mmvq_f32_smallt, pybind11::arg("raw"),
        pybind11::arg("qtype"), pybind11::arg("expert_stride"),
        pybind11::arg("off_a"), pybind11::arg("off_b"), pybind11::arg("fused"),
        pybind11::arg("x"), pybind11::arg("nrows"), pybind11::arg("tok_idx"),
        pybind11::arg("tok_start"), pybind11::arg("y"), pybind11::arg("grid"),
        pybind11::arg("nt"), pybind11::arg("slots"), pybind11::arg("act") = 0,
        pybind11::arg("act_beta") = 0.0,
        pybind11::arg("act_linear_beta") = -1.0);
  m.def("moe_dispatch", &moe_dispatch);
  m.def("moe_static_slots", &moe_static_slots);
  m.def("host_device_ptr", &host_device_ptr);
  m.def("host_alloc_mapped", &host_alloc_mapped);
}

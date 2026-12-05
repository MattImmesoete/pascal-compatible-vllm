// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Portions adapted from ggml (https://github.com/ggml-org/ggml), Copyright (c)
// 2023-2026 The ggml authors, MIT License; see NOTICE.

// Prefill prototype: grouped quantized expert GEMM on compact GGUF blocks
// (sm_61, fp32 FMA, shared-memory tiles).
//
// Same arithmetic contract as the A3 mmvq_f32 kernel: fp32 activations x
// weights decoded from the compact blocks, no activation quantization. The
// decoded weight value code*scale is exact in fp32 (<= 19 significant bits), so
// the only difference from A3 is the fp32 summation order (sequential over k
// per output; each output depends only on its own token row, so the result does
// not depend on the other tokens in the tile or on the tile size). Weight
// decoding helpers are copied from pascal_gguf_mmvq.cu (ggml format
// definitions, kvalues_iq4nl and the IQ3_S grid: Copyright (c) 2023-2026 The
// ggml authors, MIT License).
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

namespace {
__constant__ int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                              1,    13,   25,  38,  53,  69,  89,  113};

__device__ __forceinline__ float h2f(const uint8_t* p) {
  unsigned short u = (unsigned short)p[0] | ((unsigned short)p[1] << 8);
  return __half2float(__ushort_as_half(u));
}
__device__ __forceinline__ int ld32(
    const uint8_t* p) {  // 2-byte aligned load of 4 bytes
  return (int)((unsigned)p[0] | ((unsigned)p[1] << 8) | ((unsigned)p[2] << 16) |
               ((unsigned)p[3] << 24));
}
// 4 table lookups of nibbles packed in 'q4' (low nibbles -> .x, high nibbles ->
// .y), as 4 int8 per int
__device__ __forceinline__ int2 tab16(int q4) {
  int lo = 0, hi = 0;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    lo |= ((int)(uint8_t)kv[(q4 >> (8 * i)) & 15]) << (8 * i);
    hi |= ((int)(uint8_t)kv[(q4 >> (8 * i + 4)) & 15]) << (8 * i);
  }
  return make_int2(lo, hi);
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
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int en = sb * 8 + j;
    const int idx =
        (int)blk[2 + en] | ((((int)blk[66 + (en >> 3)] >> (en & 7)) & 1) << 8);
    const int sg = (blk[74 + (en >> 1)] >> (4 * (en & 1))) & 15;
    const int m = __vcmpne4(((sg & 1) << 7) | ((sg & 2) << 14) |
                                ((sg & 4) << 21) | ((sg & 8) << 28),
                            0);
    w[j] = __vsub4(((int)grid[idx]) ^ m, m);
  }
  return h2f(blk) * (float)(1 + 2 * s4);
}

template <int QT>
__device__ __forceinline__ void load_group(const uint8_t* rowp, int g,
                                           const uint32_t* grid, int* w,
                                           float& sc) {
  if (QT == 0)
    sc = group_q8_0(rowp + (long long)g * 34, w);
  else if (QT == 1)
    sc = group_iq4_nl(rowp + (long long)g * 18, w);
  else if (QT == 2)
    sc = group_iq4_xs(rowp + (long long)(g >> 3) * 136, g & 7, w);
  else
    sc = group_iq3_s(rowp + (long long)(g >> 3) * 110, g & 7, grid, w);
}
template <int QT>
constexpr long long row_bytes(int k) {
  return QT == 0   ? (k / 32) * 34LL
         : QT == 1 ? (k / 32) * 18LL
         : QT == 2 ? (k / 256) * 136LL
                   : (k / 256) * 110LL;
}

constexpr int RT = 64;  // output rows per block (per matrix)
constexpr int KG = 32;  // k per decoded group
// Test-only mutants (compiled by the mutation tests with -DF1_MUTANT_*; never
// set in production builds).
#ifdef F1_MUTANT_SKIP_LAST_GROUP
  #define F1_NGROUPS(n) ((n) - 1)
#else
  #define F1_NGROUPS(n) (n)
#endif
#ifdef F1_MUTANT_TILE_EDGE
  #define F1_TILE_LIM(ntile, TMV) ((ntile) == (TMV) ? (ntile) - 1 : (ntile))
#else
  #define F1_TILE_LIM(ntile, TMV) (ntile)
#endif
#ifdef F1_MUTANT_SCALE
  #define F1_SC(sc) ((sc) * 1.0009765625f)
#else
  #define F1_SC(sc) (sc)
#endif
// Study-control accumulation order (never set in production builds): the k
// values of every 32-group are accumulated into TWO fp32 partial sums (even k
// and odd k) that are added at the end, a legitimate re-association of the same
// exact products. Used only as the benign "different accumulation order"
// control of the grouped-GEMM acceptance study
// (F1_GROUPED_GEMM_FINAL_ACCEPTANCE.md); the compiled production kernel is
// byte-identical with the macro undefined.

// Block = 128 threads. Block (bx, e): rows [bx*RT, bx*RT+RT) of expert e; loops
// over the expert's tokens in tiles of TM = 8*TT. Per k-group: 128 threads
// decode one weight row-group each (gate rows | up rows when fused) into smem
// as exact fp32, load the TM activation rows, then each thread accumulates 4
// rows x TT tokens (x2 matrices when fused) over the 32 k values.
template <int QT, bool FUSED, int TT>
__global__ void __launch_bounds__(128)
    moe_gemm_f32_kernel(const uint8_t* __restrict__ raw,
                        long long expert_stride, long long off_a,
                        long long off_b, const float* __restrict__ x, int k,
                        int nrows, const int* __restrict__ tok_idx,
                        const int* __restrict__ tok_start,
                        float* __restrict__ y,
                        const uint32_t* __restrict__ grid_g,
                        const int* __restrict__ slots) {
  constexpr int NR = FUSED ? 2 * RT : RT;
  constexpr int TM = 8 * TT;
  __shared__ uint32_t grid_s[QT == 3 ? 512 : 1];
  __shared__ float Ws[NR][KG + 1];
  __shared__ float Xs[TM][KG + 1];
  __shared__ int tok_sm[TM];
  const int tid = threadIdx.x;
  if (QT == 3) {
    for (int i = tid; i < 512; i += 128) grid_s[i] = grid_g[i];
    __syncthreads();
  }
  const int e = blockIdx.y;
  const int row0 = blockIdx.x * RT;
  const int t0 = tok_start[e], t1 = tok_start[e + 1];
  const long long src = slots ? (long long)slots[e] : (long long)e;
  const long long rb = row_bytes<QT>(k);
  const uint8_t* wa = raw + src * expert_stride + off_a;
  const uint8_t* wb = raw + src * expert_stride + off_b;
  const int ngroups = F1_NGROUPS(k / KG);
  const int tr = tid & 15;  // row group: rows tr + 16*i
  const int tt = tid >> 4;  // token group: tokens TT*tt .. TT*tt+TT-1
  // decode assignment: thread tid < NR decodes weight row (tid < RT ? a-row :
  // b-row)
  const bool dec = tid < NR;
  const bool is_b = FUSED && tid >= RT;
  const int drow = row0 + (is_b ? tid - RT : tid);
  const uint8_t* dptr = (is_b ? wb : wa) + (long long)drow * rb;
  const bool dvalid = dec && drow < nrows;
  for (int tb = t0; tb < t1; tb += TM) {
    const int ntile = min(TM, t1 - tb);
    if (tid < TM) tok_sm[tid] = (tid < ntile) ? tok_idx[tb + tid] : 0;
    float acc[4][TT], accb[4][TT];
#ifdef F1_CTL_KSPLIT2
    float acc2[4][TT], accb2[4][TT];
#endif
#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
      for (int j = 0; j < TT; j++) {
        acc[i][j] = 0.f;
        accb[i][j] = 0.f;
#ifdef F1_CTL_KSPLIT2
        acc2[i][j] = 0.f;
        accb2[i][j] = 0.f;
#endif
      }
    }
    __syncthreads();
    for (int g = 0; g < ngroups; g++) {
      if (dec) {
        float* wrow = Ws[tid];
        if (dvalid) {
          int w[8];
          float sc;
          load_group<QT>(dptr, g, grid_s, w, sc);
          sc = F1_SC(sc);
#pragma unroll
          for (int i = 0; i < 8; i++) {
            wrow[4 * i] = sc * (float)(int8_t)(w[i]);
            wrow[4 * i + 1] = sc * (float)(int8_t)(w[i] >> 8);
            wrow[4 * i + 2] = sc * (float)(int8_t)(w[i] >> 16);
            wrow[4 * i + 3] = sc * (float)(int8_t)(w[i] >> 24);
          }
        } else {
#pragma unroll
          for (int i = 0; i < KG; i++) wrow[i] = 0.f;
        }
      }
      for (int idx = tid; idx < TM * 8;
           idx +=
           128) {  // activation tile: TM tokens x 32 floats, float4 per item
        const int tk = idx >> 3, part = idx & 7;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (tk < ntile)
          v = *reinterpret_cast<const float4*>(x + (long long)tok_sm[tk] * k +
                                               g * KG + 4 * part);
        Xs[tk][4 * part] = v.x;
        Xs[tk][4 * part + 1] = v.y;
        Xs[tk][4 * part + 2] = v.z;
        Xs[tk][4 * part + 3] = v.w;
      }
      __syncthreads();
#ifdef F1_CTL_KSPLIT2
  #pragma unroll 8
      for (int kk = 0; kk < KG; kk++) {
        float xv[TT];
  #pragma unroll
        for (int j = 0; j < TT; j++) xv[j] = Xs[TT * tt + j][kk];
  #pragma unroll
        for (int i = 0; i < 4; i++) {
          const float wv = Ws[tr + 16 * i][kk];
  #pragma unroll
          for (int j = 0; j < TT; j++) {
            if (kk & 1)
              acc2[i][j] = fmaf(wv, xv[j], acc2[i][j]);
            else
              acc[i][j] = fmaf(wv, xv[j], acc[i][j]);
          }
          if (FUSED) {
            const float wu = Ws[RT + tr + 16 * i][kk];
  #pragma unroll
            for (int j = 0; j < TT; j++) {
              if (kk & 1)
                accb2[i][j] = fmaf(wu, xv[j], accb2[i][j]);
              else
                accb[i][j] = fmaf(wu, xv[j], accb[i][j]);
            }
          }
        }
      }
#else
  #pragma unroll 8
      for (int kk = 0; kk < KG; kk++) {
        float xv[TT];
  #pragma unroll
        for (int j = 0; j < TT; j++) xv[j] = Xs[TT * tt + j][kk];
  #pragma unroll
        for (int i = 0; i < 4; i++) {
          const float wv = Ws[tr + 16 * i][kk];
  #pragma unroll
          for (int j = 0; j < TT; j++) acc[i][j] = fmaf(wv, xv[j], acc[i][j]);
          if (FUSED) {
            const float wu = Ws[RT + tr + 16 * i][kk];
  #pragma unroll
            for (int j = 0; j < TT; j++)
              accb[i][j] = fmaf(wu, xv[j], accb[i][j]);
          }
        }
      }
#endif
      __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < TT; j++) {
      const int tk = TT * tt + j;
      if (tk < F1_TILE_LIM(ntile, TM)) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const int row = row0 + tr + 16 * i;
          if (row < nrows) {
#ifdef F1_CTL_KSPLIT2
            const float a = acc[i][j] + acc2[i][j];
            const float bb = accb[i][j] + accb2[i][j];
#else
            const float a = acc[i][j];
            const float bb = accb[i][j];
#endif
            y[(long long)(tb + tk) * nrows + row] =
                FUSED ? (a / (1.f + __expf(-a))) * bb : a;
          }
        }
      }
    }
  }
}
}  // namespace

// Same contract as mmvq_f32 (minus nt): y[slot, row] for the sorted (expert,
// token) slot order; fused = gate/up + SwiGLU.
void moe_gemm_f32(torch::Tensor raw, int64_t qtype, int64_t expert_stride,
                  int64_t off_a, int64_t off_b, bool fused, torch::Tensor x,
                  int64_t nrows, torch::Tensor tok_idx, torch::Tensor tok_start,
                  torch::Tensor y, torch::Tensor grid,
                  c10::optional<torch::Tensor> slots_opt, int64_t tm = 16) {
  TORCH_CHECK(tm == 16 || tm == 32, "tm must be 16 or 32");
  TORCH_CHECK(x.dtype() == torch::kFloat32 && x.is_contiguous() && x.dim() == 2,
              "x must be contiguous float32 [T, K]");
  const int64_t k = x.size(1);
  TORCH_CHECK(k % 32 == 0, "K must be a multiple of 32");
  // this kernel decodes qtypes 0..3 and implements SwiGLU only; anything else
  // must not fall through to the IQ3_S case
  TORCH_CHECK(qtype >= 0 && qtype <= 3, "moe_gemm_f32: unsupported qtype ",
              qtype);
  const int64_t n_experts = tok_start.numel() - 1;
  if (n_experts <= 0 || tok_idx.numel() == 0) return;
  const c10::cuda::CUDAGuard guard(raw.device());
  const int* slots =
      slots_opt.has_value() ? slots_opt->data_ptr<int>() : nullptr;
  dim3 g((unsigned)((nrows + RT - 1) / RT), (unsigned)n_experts);
  auto st = at::cuda::getCurrentCUDAStream();
#define RUNG(QT, F)                                                       \
  if (tm == 16)                                                           \
    moe_gemm_f32_kernel<QT, F, 2><<<g, 128, 0, st>>>(                     \
        raw.data_ptr<uint8_t>(), expert_stride, off_a, off_b,             \
        x.data_ptr<float>(), (int)k, (int)nrows, tok_idx.data_ptr<int>(), \
        tok_start.data_ptr<int>(), y.data_ptr<float>(),                   \
        reinterpret_cast<const uint32_t*>(grid.data_ptr()), slots);       \
  else                                                                    \
    moe_gemm_f32_kernel<QT, F, 4><<<g, 128, 0, st>>>(                     \
        raw.data_ptr<uint8_t>(), expert_stride, off_a, off_b,             \
        x.data_ptr<float>(), (int)k, (int)nrows, tok_idx.data_ptr<int>(), \
        tok_start.data_ptr<int>(), y.data_ptr<float>(),                   \
        reinterpret_cast<const uint32_t*>(grid.data_ptr()), slots)
#define BYQT(F)                                        \
  switch (qtype) {                                     \
    case 0:                                            \
      RUNG(0, F);                                      \
      break;                                           \
    case 1:                                            \
      RUNG(1, F);                                      \
      break;                                           \
    case 2:                                            \
      RUNG(2, F);                                      \
      break;                                           \
    case 3:                                            \
      RUNG(3, F);                                      \
      break;                                           \
    default:                                           \
      TORCH_CHECK(false, "unsupported qtype ", qtype); \
  }
  if (fused) {
    BYQT(true)
  } else {
    BYQT(false)
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {
// out[t, :] = sum_j w[t, j] * y_all[pos[t*k + j], :] in router-slot order j =
// 0..k-1 (pos < 0: id not routed here). One block per token; deterministic
// (fixed order, no atomics), replaces the per-chunk [T, k, H] scatter buffer.
__global__ void moe_combine_f32_kernel(const float* __restrict__ y_all,
                                       const int* __restrict__ pos,
                                       const float* __restrict__ w,
                                       float* __restrict__ out, int k, int h) {
  const int t = blockIdx.x;
  for (int c = threadIdx.x; c < h; c += blockDim.x) {
    float acc = 0.f;
    for (int j = 0; j < k; j++) {
      const int p = pos[t * k + j];
      if (p >= 0) acc = fmaf(w[t * k + j], y_all[(long long)p * h + c], acc);
    }
    out[(long long)t * h + c] = acc;
  }
}
}  // namespace

void moe_combine_f32(torch::Tensor y_all, torch::Tensor pos, torch::Tensor w,
                     torch::Tensor out) {
  TORCH_CHECK(
      y_all.dtype() == torch::kFloat32 && w.dtype() == torch::kFloat32 &&
          out.dtype() == torch::kFloat32 && pos.dtype() == torch::kInt32,
      "dtypes");
  TORCH_CHECK(y_all.is_contiguous() && w.is_contiguous() &&
                  out.is_contiguous() && pos.is_contiguous(),
              "contiguity");
  const int64_t t = out.size(0), h = out.size(1), k = w.size(1);
  TORCH_CHECK(pos.numel() == t * k && y_all.size(1) == h, "shapes");
  const c10::cuda::CUDAGuard guard(out.device());
  moe_combine_f32_kernel<<<(unsigned)t, 256, 0,
                           at::cuda::getCurrentCUDAStream()>>>(
      y_all.data_ptr<float>(), pos.data_ptr<int>(), w.data_ptr<float>(),
      out.data_ptr<float>(), (int)k, (int)h);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("moe_gemm_f32", &moe_gemm_f32, py::arg("raw"), py::arg("qtype"),
        py::arg("expert_stride"), py::arg("off_a"), py::arg("off_b"),
        py::arg("fused"), py::arg("x"), py::arg("nrows"), py::arg("tok_idx"),
        py::arg("tok_start"), py::arg("y"), py::arg("grid"),
        py::arg("slots") = py::none(), py::arg("tm") = 16);
  m.def("moe_combine_f32", &moe_combine_f32);
}

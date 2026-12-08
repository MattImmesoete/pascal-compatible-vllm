// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// Pascal (sm_61) sparse paged GQA attention for Qwen4Exp QSA prefill: fp32
// SIMT, one warp per (query row, kv head).
//
// Semantics are those of `_qsa_sparse_paged_gqa_splitk_kernel` (qsa.py): each
// query row attends to the logical token ids in its packed selection row
// (columns [0, topk) bounded by the valid-count column), resolved through the
// request's block table into the paged K/V cache; invalid ids (negative, page
// outside the table, unmapped or out-of-range physical page) contribute
// nothing; a row with no valid key produces zeros; scores use scale
// head_dim^-0.5 and a numerically stable online softmax. With the optional
// output gate (shaped like q) each fp16 attention output is multiplied by
// sigmoid(gate) in fp32 and rounded to fp16 again.
//
// Differences in arithmetic (documented, tested against a float64 oracle):
// probabilities stay fp32 (the Triton kernel rounds them to fp16 before the PV
// product); the softmax scale is folded into the fp32 query; the reduction
// order over keys is a fixed sequential order (tile by tile, key by key), with
// no atomics, so the output is bit-reproducible and independent of the other
// rows.
//
// Mapping (head_dim = 256, group <= 16 query heads per kv head): lane l owns
// dims [8 l, 8 l + 8) of every key/value row (one coalesced 16-byte load per
// lane = one 512-byte row per warp). QK: each lane forms the partial dot
// product of its 8 dims for all group heads (registers hold the scaled fp32
// query slice), then a butterfly reduce-scatter (16 shuffles per key) leaves
// each head's full score on two lanes. Scores of a 32-key tile go through
// shared memory, the online softmax runs per tile, and PV accumulates p[h] *
// v[8 dims] into 8 fp32 accumulators per head per lane. K and V rows are loaded
// through a software prefetch ring (PFD keys ahead; the first V rows are
// requested before the softmax) because the kernel is latency-bound at the 8
// resident warps per SM that 242 registers per thread allow. No block-level
// synchronization is needed (a CTA only groups independent warps).
//
// Licensing: original code for this fork (Apache-2.0).
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#ifndef QSA_TILE
  #define QSA_TILE 32
#endif
#ifndef QSA_WARPS
  #define QSA_WARPS 4
#endif
#ifndef QSA_MINBLOCKS
  #define QSA_MINBLOCKS 2
#endif
#ifndef QSA_PFD
  #define QSA_PFD 4
#endif
// Compile-time test mutants (tests/test_f1_qsa_pascal.py); never defined in
// production builds.
#ifndef QSA_MUTANT
  #define QSA_MUTANT 0
#endif

namespace {
constexpr int D = 256;
constexpr int LD = 8;  // dims per lane
constexpr float LOG2E = 1.4426950408889634f;
constexpr float NEG = -1.0e20f;
constexpr int TILE = QSA_TILE;
constexpr int PADH = 16;
constexpr int PFD = QSA_PFD;
static_assert(PFD >= 1 && PFD <= TILE, "prefetch distance");

__device__ __forceinline__ void unpack8(const uint4 u, float* f) {
  const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 t = __half22float2(h[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
  }
}

// One lane's 8 dims of a K or V row. fp16: `off` counts halves and the 16 bytes
// are loaded as one uint4. int8_per_token_head (I8): `off` counts bytes, the 8
// bytes go to .x/.y and the row's fp32 scale (the 4 bytes after its D data
// bytes) to .z. K rows are 8-byte aligned, V rows only 4-byte, so two words.
template <bool I8>
__device__ __forceinline__ uint4 ldrow(const void* base, long long off,
                                       int lane, bool ok) {
  if (!ok) return make_uint4(0u, 0u, 0u, 0u);
  if constexpr (I8) {
    const signed char* row = reinterpret_cast<const signed char*>(base) + off;
    const unsigned* w = reinterpret_cast<const unsigned*>(row + lane * LD);
    return make_uint4(__ldg(w), __ldg(w + 1),
                      __ldg(reinterpret_cast<const unsigned*>(row + D)), 0u);
  } else {
    return __ldg(reinterpret_cast<const uint4*>(
        reinterpret_cast<const __half*>(base) + off + lane * LD));
  }
}

// The 8 values as floats and the factor still to be applied to them (the int8
// row scale, folded into the score or probability rather than every element).
template <bool I8>
__device__ __forceinline__ float unpack_row(const uint4 u, float* f) {
  if constexpr (I8) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      f[i] = static_cast<float>(static_cast<signed char>(u.x >> (8 * i)));
      f[4 + i] = static_cast<float>(static_cast<signed char>(u.y >> (8 * i)));
    }
    return __uint_as_float(u.z);
  } else {
    unpack8(u, f);
    return 1.0f;
  }
}

// G per-head floats from shared memory as G / 4 float4 loads (G = 12: the three
// loads the kernel was written with).
template <int G>
__device__ __forceinline__ void load_heads(const float* src, float* dst) {
  static_assert(G % 4 == 0 && G <= PADH,
                "group must be a multiple of 4 and at most 16");
#pragma unroll
  for (int c = 0; c < G / 4; c++) {
    const float4 v = reinterpret_cast<const float4*>(src)[c];
    dst[4 * c] = v.x;
    dst[4 * c + 1] = v.y;
    dst[4 * c + 2] = v.z;
    dst[4 * c + 3] = v.w;
  }
}

template <int G, bool I8>
__global__ void __launch_bounds__(QSA_WARPS * 32, QSA_MINBLOCKS)
    qsa_simt_kernel(const __half* __restrict__ q, const void* __restrict__ kc,
                    const void* __restrict__ vc, const int* __restrict__ idx,
                    const int* __restrict__ bt, const int* __restrict__ t2r,
                    __half* __restrict__ out, long long sq_row,
                    long long sq_head, long long sk_block, long long sk_token,
                    long long sk_head, long long sv_block, long long sv_token,
                    long long sv_head, long long s_idx, long long s_bt,
                    long long so_row, long long so_head, int rows,
                    int num_blocks, int num_req, int topk, int page, int page_w,
                    int kv_heads, const __half* __restrict__ gate,
                    long long sg_row, long long sg_head) {
  extern __shared__ __align__(16) float smem_f[];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int pair = blockIdx.x * QSA_WARPS + wid;
  if (pair >= rows * kv_heads) return;
  const int row = pair / kv_heads, kvh = pair - row * kv_heads;
  float* S = smem_f + wid * (TILE * PADH + 2 * PADH +
                             2 * TILE);  // [TILE][PADH] scores/probabilities
  float* A = S + TILE * PADH;            // [PADH] alpha
  float* Lr = A + PADH;                  // [PADH] running normalizer
  long long* OFF = reinterpret_cast<long long*>(
      Lr + PADH);  // [TILE] element offsets (-1 = invalid)

  const int request = t2r[row];
  const bool req_ok = request >= 0 && request < num_req;
  const int safe_req = min(max(request, 0), num_req - 1);
  const int count = idx[(long long)row * s_idx + topk];
#if QSA_MUTANT == 6  // causal tail dropped (count - 1)
  const int nvalid = max(min(count, topk) - 1, 0);
#else
  const int nvalid = min(count, topk);
#endif

  // scaled fp32 query slice: qf[h][i] = q[row, kvh*G + h, 8 lane + i] * D^-0.5
  // * log2(e)
  float qf[G][LD], acc[G][LD];
#if QSA_MUTANT == 4  // wrong softmax scale
  const float qscale = 0.125f * LOG2E;
#else
  const float qscale = 0.0625f * LOG2E;  // 256^-0.5 = 1/16 exactly
#endif
#pragma unroll
  for (int h = 0; h < G; h++) {
    uint4 u = *reinterpret_cast<const uint4*>(
        q + (long long)row * sq_row + (long long)(kvh * G + h) * sq_head +
        lane * LD);
    unpack8(u, qf[h]);
#pragma unroll
    for (int i = 0; i < LD; i++) {
      qf[h][i] *= qscale;
      acc[h][i] = 0.f;
    }
  }
  // head owned by this lane after the reduce-scatter: 8*b4 + 4*b3 + 2*b2 + b1
  // (bits of the lane id); heads >= G are padding.
  const int my_head = ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 +
                      ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
  float run_m = NEG,
        run_l =
            0.f;  // softmax statistics, meaningful on lane h < PADH for head h

  for (int t0 = 0; t0 < nvalid; t0 += TILE) {
    // ---- resolve this tile's keys: lane j handles column t0 + j
    {
      const int col = t0 + lane;
      int tok = -1;
      if (col < nvalid) tok = idx[(long long)row * s_idx + col];
      const int safe_tok = max(tok, 0);
      const int lpage = safe_tok / page;
      bool ok = req_ok && tok >= 0 && lpage < page_w;
      int phys = -1;
      if (ok) phys = bt[(long long)safe_req * s_bt + min(lpage, page_w - 1)];
      ok = ok && phys >= 0 && phys < num_blocks;
      long long off = -1;
      if (ok)
        off = (long long)phys * sk_block +
              (long long)(safe_tok - lpage * page) * sk_token +
              (long long)kvh * sk_head;
#if QSA_MUTANT == 1  // wrong physical page: ignore the block table
      if (ok)
        off = (long long)lpage * sk_block +
              (long long)(safe_tok - lpage * page) * sk_token +
              (long long)kvh * sk_head;
#endif
#if QSA_MUTANT == \
    2  // treat padded/invalid entries inside the counted region as token 0
      if (!ok && col < nvalid) off = (long long)kvh * sk_head;
#endif
      OFF[lane] = off;
    }
    __syncwarp();
#if QSA_MUTANT == 3  // drop the last key of every tile
    const int nk = max(min(TILE, nvalid - t0) - 1, 0);
#else
    const int nk = min(TILE, nvalid - t0);
#endif
    // ---- QK with a software prefetch ring (PFD keys ahead)
    uint4 kr[PFD];
#pragma unroll
    for (int u = 0; u < PFD; u++) {
      const long long o = OFF[u];
      kr[u] = ldrow<I8>(kc, o, lane, u < nk && o >= 0);
    }
    for (int jb = 0; jb < nk; jb += PFD) {
#pragma unroll
      for (int u = 0; u < PFD; u++) {
        const int j = jb + u;
        const long long o = OFF[j];
        const uint4 cur = kr[u];
        const int jn = j + PFD;
        if (jn < TILE) {
          const long long on = OFF[jn];
          kr[u] = ldrow<I8>(kc, on, lane, jn < nk && on >= 0);
        }
        float s = NEG;
        if (j < nk && o >= 0) {
          float kf[LD];
          const float ks = unpack_row<I8>(cur, kf);
          float v[PADH];
#pragma unroll
          for (int h = 0; h < PADH; h++) {
            float a = 0.f;
            if (h < G) {
#pragma unroll
              for (int i = 0; i < LD; i++) a = fmaf(qf[h][i], kf[i], a);
            }
            if constexpr (I8) a *= ks;
            v[h] = a;
          }
          // butterfly reduce-scatter over 32 lanes (16 shuffles)
          float r8[8], r4[4], r2[2], r1;
          bool hi = lane & 16;
#pragma unroll
          for (int i = 0; i < 8; i++) {
            float send = hi ? v[i] : v[i + 8], keep = hi ? v[i + 8] : v[i];
            r8[i] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
          }
          hi = lane & 8;
#pragma unroll
          for (int i = 0; i < 4; i++) {
            float send = hi ? r8[i] : r8[i + 4], keep = hi ? r8[i + 4] : r8[i];
            r4[i] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
          }
          hi = lane & 4;
#pragma unroll
          for (int i = 0; i < 2; i++) {
            float send = hi ? r4[i] : r4[i + 2], keep = hi ? r4[i + 2] : r4[i];
            r2[i] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
          }
          hi = lane & 2;
          {
            float send = hi ? r2[0] : r2[1], keep = hi ? r2[1] : r2[0];
            r1 = keep + __shfl_xor_sync(0xffffffffu, send, 2);
          }
          r1 += __shfl_xor_sync(0xffffffffu, r1, 1);
          s = r1;
        }
        // lanes with even index write their head's score (sentinel for invalid
        // keys); keys j >= nk are never read
        if (j < nk && (lane & 1) == 0)
          S[j * PADH + my_head] = (o >= 0) ? s : NEG;
      }
    }
    // the first V rows are requested now: their latency hides behind the
    // softmax below
    uint4 vr[PFD];
#pragma unroll
    for (int u = 0; u < PFD; u++) {
      const long long o = OFF[u];
      vr[u] = ldrow<I8>(vc, o, lane, u < nk && o >= 0);
    }
    __syncwarp();
    // ---- online softmax over the tile: lane h (< PADH) owns head h
    if (lane < PADH) {
      float tm = NEG;
      for (int j = 0; j < nk; j++) tm = fmaxf(tm, S[j * PADH + lane]);
      const float m_new = fmaxf(run_m, tm);
      const float alpha = exp2f(run_m - m_new);
      float lsum = 0.f;
      for (int j = 0; j < nk; j++) {
        const float sc = S[j * PADH + lane];
        const float p = sc > -1.0e19f ? exp2f(sc - m_new) : 0.f;
        S[j * PADH + lane] = p;
        lsum += p;
      }
#if QSA_MUTANT == 8  // wrong normalisation: previous normalizer not rescaled
      run_l = run_l + lsum;
#else
      run_l = run_l * alpha + lsum;
#endif
      run_m = m_new;
      A[lane] = alpha;
    }
    __syncwarp();
    {
      float a[G];
      load_heads<G>(A, a);
#if QSA_MUTANT != \
    5  // mutant 5: stale accumulator (no rescale when the running max moves)
  #pragma unroll
      for (int h = 0; h < G; h++)
  #pragma unroll
        for (int i = 0; i < LD; i++) acc[h][i] *= a[h];
#endif
    }
    // ---- PV (prefetch ring over V rows)
    for (int jb = 0; jb < nk; jb += PFD) {
#pragma unroll
      for (int u = 0; u < PFD; u++) {
        const int j = jb + u;
        const long long o = OFF[j];
        const uint4 cur = vr[u];
        const int jn = j + PFD;
        if (jn < TILE) {
          const long long on = OFF[jn];
          vr[u] = ldrow<I8>(vc, on, lane, jn < nk && on >= 0);
        }
        if (j < nk && o >= 0) {
          float vf[LD];
          float vs = unpack_row<I8>(cur, vf);
#if QSA_MUTANT == 7  // V always read from kv head 0's slot of the same token
          vs = unpack_row<I8>(
              ldrow<I8>(vc, o - (long long)kvh * sk_head, lane, true), vf);
#endif
          float p[G];
          load_heads<G>(S + j * PADH, p);
          if constexpr (I8) {
#pragma unroll
            for (int h = 0; h < G; h++) p[h] *= vs;
          }
#pragma unroll
          for (int h = 0; h < G; h++)
#pragma unroll
            for (int i = 0; i < LD; i++)
              acc[h][i] = fmaf(p[h], vf[i], acc[h][i]);
        }
      }
    }
    __syncwarp();
  }
  // ---- finalize
  if (lane < PADH) Lr[lane] = run_l;
  __syncwarp();
#pragma unroll
  for (int h = 0; h < G; h++) {
    const float l = Lr[h];
    const float inv = l > 0.f ? 1.0f / fmaxf(l, 1.0e-20f) : 0.f;
    float o8[LD];
#pragma unroll
    for (int i = 0; i < LD; i++) o8[i] = l > 0.f ? acc[h][i] * inv : 0.f;
    uint4 u;
    __half2* hp = reinterpret_cast<__half2*>(&u);
#pragma unroll
    for (int i = 0; i < 4; i++)
      hp[i] = __floats2half2_rn(o8[2 * i], o8[2 * i + 1]);
    if (gate) {  // output gate: the attention output is rounded to fp16 first,
                 // then multiplied by sigmoid(gate) in fp32
      const uint4 gu = *reinterpret_cast<const uint4*>(
          gate + (long long)row * sg_row + (long long)(kvh * G + h) * sg_head +
          lane * LD);
      float g8[LD];
      unpack8(gu, g8);
      unpack8(u, o8);
#pragma unroll
      for (int i = 0; i < LD; i++) o8[i] *= 1.f / (1.f + expf(-g8[i]));
#pragma unroll
      for (int i = 0; i < 4; i++)
        hp[i] = __floats2half2_rn(o8[2 * i], o8[2 * i + 1]);
    }
    *reinterpret_cast<uint4*>(out + (long long)row * so_row +
                              (long long)(kvh * G + h) * so_head + lane * LD) =
        u;
  }
}
}  // namespace

void qsa_simt(torch::Tensor q, torch::Tensor kc, torch::Tensor vc,
              torch::Tensor idx, torch::Tensor bt, torch::Tensor t2r,
              torch::Tensor out, int64_t topk, int64_t group,
              c10::optional<torch::Tensor> gate) {
  const bool i8 = kc.scalar_type() == at::kChar;
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kHalf &&
                  kc.scalar_type() == (i8 ? at::kChar : at::kHalf) &&
                  vc.scalar_type() == kc.scalar_type(),
              "fp16 CUDA queries with fp16 or int8 K/V caches required");
  TORCH_CHECK(
      q.dim() == 3 && q.size(2) == D && kc.dim() == 4 && kc.size(3) == D,
      "head_dim must be 256");
  TORCH_CHECK(idx.scalar_type() == at::kInt && bt.scalar_type() == at::kInt &&
                  t2r.scalar_type() == at::kInt,
              "int32 index tensors required");
  TORCH_CHECK(q.stride(2) == 1 && kc.stride(3) == 1 && vc.stride(3) == 1 &&
                  idx.stride(1) == 1 && bt.stride(1) == 1 && out.stride(2) == 1,
              "unit inner strides");
  TORCH_CHECK(idx.size(1) == topk + 1, "packed indices need topk + 1 columns");
  const int64_t kv_heads = kc.size(2);
  TORCH_CHECK(q.size(1) == kv_heads * group && (group == 8 || group == 12),
              "group size (query heads per kv head) must be 8 (Qwen4-35B-A3B) "
              "or 12 (Qwen3.8-Flash-Next)");
  // int8 rows: K 8-byte aligned (V follows the K data and scale: 4-byte).
  const uintptr_t k_align = i8 ? 8 : 16, v_align = i8 ? 4 : 16;
  TORCH_CHECK(((uintptr_t)q.data_ptr() % 16) == 0 &&
                  ((uintptr_t)kc.data_ptr() % k_align) == 0 &&
                  ((uintptr_t)vc.data_ptr() % v_align) == 0 &&
                  ((uintptr_t)out.data_ptr() % 16) == 0,
              "aligned base pointers required");
  TORCH_CHECK((q.stride(0) % 8) == 0 && (q.stride(1) % 8) == 0 &&
                  (kc.stride(0) % 8) == 0 && (kc.stride(1) % 8) == 0 &&
                  (kc.stride(2) % 8) == 0 && (vc.stride(0) % 8) == 0 &&
                  (vc.stride(1) % 8) == 0 && (vc.stride(2) % 8) == 0 &&
                  (out.stride(0) % 8) == 0 && (out.stride(1) % 8) == 0,
              "16-byte aligned strides required");
  TORCH_CHECK(kc.stride(0) == vc.stride(0) && kc.stride(1) == vc.stride(1) &&
                  kc.stride(2) == vc.stride(2),
              "K and V caches must share strides");
  const __half* gate_ptr = nullptr;
  long long sg_row = 0, sg_head = 0;
  if (gate.has_value()) {
    const torch::Tensor& g = *gate;
    TORCH_CHECK(g.device() == q.device() && g.scalar_type() == at::kHalf &&
                    g.sizes() == q.sizes() && g.stride(2) == 1,
                "the output gate must be an fp16 tensor shaped like q on the "
                "same device");
    TORCH_CHECK(((uintptr_t)g.data_ptr() % 16) == 0 && (g.stride(0) % 8) == 0 &&
                    (g.stride(1) % 8) == 0,
                "16-byte aligned output gate required");
    gate_ptr = (const __half*)g.data_ptr();
    sg_row = g.stride(0);
    sg_head = g.stride(1);
  }
  const int rows = (int)q.size(0);
  if (rows == 0) return;
  const c10::cuda::CUDAGuard guard(q.device());
  const int pairs = rows * (int)kv_heads;
  const int blocks = (pairs + QSA_WARPS - 1) / QSA_WARPS;
  const size_t smem =
      (size_t)QSA_WARPS * (TILE * PADH + 2 * PADH + 2 * TILE) * sizeof(float);
#define QSA_LAUNCH(G_, I8_)                                                   \
  qsa_simt_kernel<G_, I8_>                                                    \
      <<<blocks, QSA_WARPS * 32, smem, c10::cuda::getCurrentCUDAStream()>>>(  \
          (const __half*)q.data_ptr(), kc.data_ptr(), vc.data_ptr(),          \
          idx.data_ptr<int>(),                                                \
          bt.data_ptr<int>(), t2r.data_ptr<int>(), (__half*)out.data_ptr(),   \
          q.stride(0), q.stride(1), kc.stride(0), kc.stride(1), kc.stride(2), \
          vc.stride(0), vc.stride(1), vc.stride(2), idx.stride(0),            \
          bt.stride(0), out.stride(0), out.stride(1), rows, (int)kc.size(0),  \
          (int)bt.size(0), (int)topk, (int)kc.size(1), (int)bt.size(1),       \
          (int)kv_heads, gate_ptr, sg_row, sg_head)
  if (group == 8) {
    if (i8) {
      QSA_LAUNCH(8, true);
    } else {
      QSA_LAUNCH(8, false);
    }
  } else {
    if (i8) {
      QSA_LAUNCH(12, true);
    } else {
      QSA_LAUNCH(12, false);
    }
  }
#undef QSA_LAUNCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("qsa_simt", &qsa_simt, py::arg("q"), py::arg("kc"), py::arg("vc"),
        py::arg("idx"), py::arg("bt"), py::arg("t2r"), py::arg("out"),
        py::arg("topk"), py::arg("group"), py::arg("gate") = py::none());
}

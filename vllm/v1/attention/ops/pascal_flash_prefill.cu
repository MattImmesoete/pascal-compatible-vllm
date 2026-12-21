// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// Flash-style prefill attention for sm_61 (no tensor cores, slow fp16): fp32
// FMA with register tiling.  One block handles BQ query tokens x G query heads
// (64 rows) of one KV head against 32-key tiles of the paged cache.
//
//   QK^T: each thread owns 4 rows x 2 keys; Q^T sits in shared memory as fp16
//         (converted when read), K^T as fp32.
//   softmax: online, the 16 threads that share a row combine by shuffles.
//   PV:   each thread owns 4 rows x 8 head dims; P^T and V sit in shared
//   memory.
//
// Causal, optional sliding window, head size 128, G = 4, 8 or 16 query heads
// per KV head, fp16 queries and an fp16 or int8-per-token-head cache.
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

namespace {

constexpr int kD = 128;
constexpr int kRows = 64;  // query rows per block
constexpr int kKeys = 32;  // keys per tile
constexpr int kThreads = 256;
constexpr int kQtLd = 72;  // halves per row of Q^T (64 + pad)
constexpr int kKtLd = 36;  // floats per row of K^T (32 + pad)
constexpr int kVLd = 132;  // floats per row of V (128 + pad)
constexpr int kPtLd = 68;  // floats per row of P^T (64 + pad)
constexpr float kLog2e = 1.4426950408889634f;

struct Params {
  const __half* q;
  const void* k;
  const void* v;
  const float* ks;
  const float* vs;
  const int* block_table;
  const int* cu_seqlens_q;
  const int* seq_lens;
  __half* out;
  float scale;  // softmax scale * log2(e)
  int num_seqs, bt_stride, window,
      block_shift;  // cache block size = 1 << block_shift
  int64_t q_s0, q_s1, o_s0, o_s1;
  int64_t sk0, sk1, sk2, sv0, sv1, sv2;
  int64_t ks_blk, ks_slot, ks_head, vs_blk, vs_slot, vs_head;
};

// 16 consecutive head dims of one cache row as floats.  MODE 0: fp16 rows;
// MODE 1: int8 rows times the per-token scale s; MODE 2: int4 rows (two nibbles
// per byte, even channel in the low one) as (nibble - zp) * s.  Rows of the
// quantized caches are only 4-byte aligned.
template <int MODE>
__device__ __forceinline__ void load16(const void* base, int64_t row, int dc,
                                       float (&x)[16], float s, float zp) {
  if constexpr (MODE == 0) {
    const uint4* u = reinterpret_cast<const uint4*>(
        static_cast<const __half*>(base) + row + dc);
    uint4 a = __ldg(u), b = __ldg(u + 1);
    const __half2* h = reinterpret_cast<const __half2*>(&a);
    const __half2* g = reinterpret_cast<const __half2*>(&b);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float2 f = __half22float2(h[i]);
      x[2 * i] = f.x;
      x[2 * i + 1] = f.y;
      f = __half22float2(g[i]);
      x[8 + 2 * i] = f.x;
      x[8 + 2 * i + 1] = f.y;
    }
  } else if constexpr (MODE == 1) {
    const int* u = reinterpret_cast<const int*>(
        static_cast<const signed char*>(base) + row + dc);
#pragma unroll
    for (int w = 0; w < 4; w++) {
      const int a = __ldg(u + w);
      const signed char* c = reinterpret_cast<const signed char*>(&a);
#pragma unroll
      for (int i = 0; i < 4; i++) x[4 * w + i] = (float)c[i] * s;
    }
  } else {
    const unsigned* u = reinterpret_cast<const unsigned*>(
        static_cast<const unsigned char*>(base) + row + dc / 2);
#pragma unroll
    for (int w = 0; w < 2; w++) {
      const unsigned a = __ldg(u + w);
#pragma unroll
      for (int i = 0; i < 8; i++)
        x[8 * w + i] = ((float)((a >> (4 * i)) & 0xF) - zp) * s;
    }
  }
}

template <int MODE, int G>
__global__ void __launch_bounds__(kThreads, 2) flash_prefill_kernel(Params p) {
  constexpr int BQ = kRows / G;
  __shared__ __align__(16) __half Qt[kD][kQtLd];
  // K^T is read only by QK^T and V only by PV: one buffer serves both.
  __shared__ __align__(16) float kv_smem[kD * kKtLd];
  __shared__ __align__(16) float Pt[kKeys][kPtLd];
  static_assert(kKeys * kVLd <= kD * kKtLd, "V must fit in the K^T buffer");
  float (*Kt)[kKtLd] = reinterpret_cast<float (*)[kKtLd]>(kv_smem);
  float (*Vs)[kVLd] = reinterpret_cast<float (*)[kVLd]>(kv_smem);

  const int tid = threadIdx.x;
  const int ty = tid >> 4, tx = tid & 15;
  const int kvh = blockIdx.y;

  // Sequence of this query block (binary search over the per-sequence block
  // starts).
  int lo = 0, hi = p.num_seqs - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (p.cu_seqlens_q[mid] / BQ + mid <= (int)blockIdx.x)
      lo = mid;
    else
      hi = mid - 1;
  }
  const int seq = lo;
  const int start = p.cu_seqlens_q[seq];
  const int qlen = p.cu_seqlens_q[seq + 1] - start;
  const int qb = blockIdx.x - (start / BQ + seq);
  if (qb * BQ >= qlen) return;
  const int seq_len = p.seq_lens[seq];
  const int ctx = seq_len - qlen;

  // Q^T: row r = (token r / G, head r % G) of this block.
  for (int i = tid; i < kRows * (kD / 8); i += kThreads) {
    const int r = i / (kD / 8), c = (i % (kD / 8)) * 8;
    const int tok = qb * BQ + r / G;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (tok < qlen)
      v = __ldg(reinterpret_cast<const uint4*>(
          p.q + (int64_t)(start + tok) * p.q_s0 +
          (int64_t)(kvh * G + r % G) * p.q_s1 + c));
    const __half* h = reinterpret_cast<const __half*>(&v);
#pragma unroll
    for (int e = 0; e < 8; e++) Qt[c + e][r] = h[e];
  }

  int qabs[4];
  bool qvalid[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int tok = qb * BQ + (ty * 4 + i) / G;
    qvalid[i] = tok < qlen;
    qabs[i] = ctx + tok;
  }
  const int first_abs = ctx + qb * BQ;
  const int last_abs = ctx + min(qlen, (qb + 1) * BQ) - 1;
  const int jhi = (last_abs + kKeys) / kKeys;
  const int jlo = p.window > 0 ? max(first_abs - p.window + 1, 0) / kKeys : 0;

  float m_i[4], l_i[4], acc[4][8];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    m_i[i] = -INFINITY;
    l_i[i] = 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) acc[i][e] = 0.f;
  }

  constexpr bool kQuant = MODE != 0;

  for (int j = jlo; j < jhi; j++) {
    __syncthreads();  // previous tile's reads of the K/V buffer and Pt are done
    // Load the tile: thread (key = tid & 31, 16 head dims starting at (tid >>
    // 5) * 16). K goes to shared memory now, V stays in registers until QK^T is
    // done.
    const int key = tid & 31, dc = (tid >> 5) * 16;
    float vx[16];
    {
      const int kpos = j * kKeys + key;
      const bool ok = kpos <= last_abs;
      int64_t phys = 0;
      int slot = 0;
      if (ok) {
        phys =
            p.block_table[(int64_t)seq * p.bt_stride + (kpos >> p.block_shift)];
        slot = kpos & ((1 << p.block_shift) - 1);
      }
      float ksc = 1.f, vsc = 1.f, kzp = 0.f, vzp = 0.f;
      if (ok && kQuant) {
        const float kraw =
            __ldg(p.ks + phys * p.ks_blk + slot * p.ks_slot + kvh * p.ks_head);
        const float vraw =
            __ldg(p.vs + phys * p.vs_blk + slot * p.vs_slot + kvh * p.vs_head);
        if constexpr (MODE == 2) {
          // The 4-bit zero point rides in the low mantissa bits of the scale.
          const unsigned kb = __float_as_uint(kraw), vb = __float_as_uint(vraw);
          ksc = __uint_as_float(kb & 0xFFFFFFF0u);
          vsc = __uint_as_float(vb & 0xFFFFFFF0u);
          kzp = (float)(kb & 0xF);
          vzp = (float)(vb & 0xF);
        } else {
          ksc = kraw;
          vsc = vraw;
        }
      }
      float kx[16];
      if (ok) {
        load16<MODE>(p.k, phys * p.sk0 + slot * p.sk1 + kvh * p.sk2, dc, kx,
                     ksc, kzp);
        load16<MODE>(p.v, phys * p.sv0 + slot * p.sv1 + kvh * p.sv2, dc, vx,
                     vsc, vzp);
      } else {
#pragma unroll
        for (int e = 0; e < 16; e++) kx[e] = vx[e] = 0.f;
      }
#pragma unroll
      for (int e = 0; e < 16; e++) Kt[dc + e][key] = kx[e];
    }
    __syncthreads();

    // S = Q K^T for 4 rows x 2 keys.
    float s[4][2];
#pragma unroll
    for (int i = 0; i < 4; i++) s[i][0] = s[i][1] = 0.f;
#pragma unroll 8
    for (int d = 0; d < kD; d++) {
      const uint2 qh = *reinterpret_cast<const uint2*>(&Qt[d][ty * 4]);
      const __half2* qh2 = reinterpret_cast<const __half2*>(&qh);
      const float2 q01 = __half22float2(qh2[0]), q23 = __half22float2(qh2[1]);
      const float2 kk = *reinterpret_cast<const float2*>(&Kt[d][tx * 2]);
      s[0][0] = fmaf(q01.x, kk.x, s[0][0]);
      s[0][1] = fmaf(q01.x, kk.y, s[0][1]);
      s[1][0] = fmaf(q01.y, kk.x, s[1][0]);
      s[1][1] = fmaf(q01.y, kk.y, s[1][1]);
      s[2][0] = fmaf(q23.x, kk.x, s[2][0]);
      s[2][1] = fmaf(q23.x, kk.y, s[2][1]);
      s[3][0] = fmaf(q23.y, kk.x, s[3][0]);
      s[3][1] = fmaf(q23.y, kk.y, s[3][1]);
    }

    // Mask, online softmax (base 2), P^T to shared memory.
    float alpha[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float pr[2];
      float rmax = -INFINITY;
#pragma unroll
      for (int c = 0; c < 2; c++) {
        const int kpos = j * kKeys + tx * 2 + c;
        bool allowed = qvalid[i] && kpos <= qabs[i] && kpos <= last_abs;
        if (p.window > 0) allowed = allowed && kpos > qabs[i] - p.window;
        pr[c] = allowed ? s[i][c] * p.scale : -INFINITY;
        rmax = fmaxf(rmax, pr[c]);
      }
#pragma unroll
      for (int o = 1; o < 16; o <<= 1)
        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, o));
      const float m_new = fmaxf(m_i[i], rmax);
      const float m_safe = m_new == -INFINITY ? 0.f : m_new;
      alpha[i] = exp2f(m_i[i] - m_safe);
      float ps = 0.f;
#pragma unroll
      for (int c = 0; c < 2; c++) {
        pr[c] = exp2f(pr[c] - m_safe);
        ps += pr[c];
        Pt[tx * 2 + c][ty * 4 + i] = pr[c];
      }
      l_i[i] = l_i[i] * alpha[i] + ps;
      m_i[i] = m_new;
    }
    __syncthreads();  // everyone is done with K^T: V takes over the buffer
#pragma unroll
    for (int e = 0; e < 16; e += 4)
      *reinterpret_cast<float4*>(&Vs[key][dc + e]) =
          make_float4(vx[e], vx[e + 1], vx[e + 2], vx[e + 3]);
    __syncthreads();

    // O = alpha * O + P V for 4 rows x 8 dims.
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int e = 0; e < 8; e++) acc[i][e] *= alpha[i];
    // Longer independent PV chains improve scheduling for packed INT4 KV.
#pragma unroll (MODE == 2 ? 16 : 4)
    for (int kk = 0; kk < kKeys; kk++) {
      const float4 pp = *reinterpret_cast<const float4*>(&Pt[kk][ty * 4]);
      const float4 v0 = *reinterpret_cast<const float4*>(&Vs[kk][tx * 8]);
      const float4 v1 = *reinterpret_cast<const float4*>(&Vs[kk][tx * 8 + 4]);
      const float pv[4] = {pp.x, pp.y, pp.z, pp.w};
      const float vv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int e = 0; e < 8; e++) acc[i][e] = fmaf(pv[i], vv[e], acc[i][e]);
    }
  }

  // Row sums are partial per thread: combine the 16 threads of a row, then
  // write.
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float l = l_i[i];
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
    const float inv = l == 0.f ? 0.f : 1.f / l;
    const int r = ty * 4 + i;
    const int tok = qb * BQ + r / G;
    if (tok < qlen) {
      __half2 o[4];
#pragma unroll
      for (int e = 0; e < 4; e++)
        o[e] = __floats2half2_rn(acc[i][2 * e] * inv, acc[i][2 * e + 1] * inv);
      *reinterpret_cast<uint4*>(p.out + (int64_t)(start + tok) * p.o_s0 +
                                (int64_t)(kvh * G + r % G) * p.o_s1 + tx * 8) =
          *reinterpret_cast<uint4*>(o);
    }
  }
}

template <int MODE, int G>
void launch(const Params& p, int num_blocks, int kv_heads) {
  dim3 grid(num_blocks, kv_heads);
  flash_prefill_kernel<MODE, G>
      <<<grid, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void flash_prefill(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                   torch::Tensor out, torch::Tensor cu_seqlens_q,
                   torch::Tensor seq_lens, torch::Tensor block_table,
                   double scale, int64_t window,
                   c10::optional<torch::Tensor> k_scale,
                   c10::optional<torch::Tensor> v_scale) {
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == torch::kHalf &&
              out.scalar_type() == torch::kHalf);
  // Cache format: fp16, int8 (per-token-head scale) or packed int4 (head dim /
  // 2 bytes).
  const int mode = k.scalar_type() == torch::kHalf
                       ? 0
                       : (k.scalar_type() == torch::kInt8 ? 1 : 2);
  TORCH_CHECK(q.size(2) == kD && q.stride(2) == 1 && out.stride(2) == 1 &&
                  k.stride(3) == 1 && v.stride(3) == 1 &&
                  k.size(3) >= (mode == 2 ? kD / 2 : kD),
              "head size 128 with a contiguous head dimension: q ", q.sizes(),
              q.strides(), " out ", out.strides(), " k ", k.sizes(),
              k.strides(), " v ", v.sizes(), v.strides());
  const int64_t block_size = v.size(1);
  TORCH_CHECK(block_size >= 1 && (block_size & (block_size - 1)) == 0,
              "cache block size must be a power of two");
  const int num_seqs = seq_lens.numel();
  const int kv_heads = k.size(2), G = q.size(1) / kv_heads;
  const bool quant = k_scale.has_value();
  const c10::cuda::CUDAGuard guard(q.device());
  Params p{};
  p.q = reinterpret_cast<const __half*>(q.data_ptr<at::Half>());
  p.k = k.data_ptr();
  p.v = v.data_ptr();
  p.block_table = block_table.data_ptr<int>();
  p.cu_seqlens_q = cu_seqlens_q.data_ptr<int>();
  p.seq_lens = seq_lens.data_ptr<int>();
  p.out = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  p.scale = (float)scale * kLog2e;
  p.num_seqs = num_seqs;
  p.bt_stride = block_table.stride(0);
  p.window = (int)window;
  p.block_shift = __builtin_ctzll(block_size);
  p.q_s0 = q.stride(0);
  p.q_s1 = q.stride(1);
  p.o_s0 = out.stride(0);
  p.o_s1 = out.stride(1);
  p.sk0 = k.stride(0);
  p.sk1 = k.stride(1);
  p.sk2 = k.stride(2);
  p.sv0 = v.stride(0);
  p.sv1 = v.stride(1);
  p.sv2 = v.stride(2);
  if (quant) {
    TORCH_CHECK(mode != 0 && v.scalar_type() == k.scalar_type());
    p.ks = k_scale->data_ptr<float>();
    p.vs = v_scale->data_ptr<float>();
    p.ks_blk = k_scale->stride(0);
    p.ks_slot = k_scale->stride(1);
    p.ks_head = k_scale->stride(2);
    p.vs_blk = v_scale->stride(0);
    p.vs_slot = v_scale->stride(1);
    p.vs_head = v_scale->stride(2);
  } else {
    TORCH_CHECK(mode == 0 && v.scalar_type() == torch::kHalf);
  }
  const int bq = kRows / G;
  const int num_blocks = q.size(0) / bq + num_seqs;
#define DISPATCH(G_)                          \
  if (G == G_) {                              \
    if (mode == 0)                            \
      launch<0, G_>(p, num_blocks, kv_heads); \
    else if (mode == 1)                       \
      launch<1, G_>(p, num_blocks, kv_heads); \
    else                                      \
      launch<2, G_>(p, num_blocks, kv_heads); \
    return;                                   \
  }
  DISPATCH(4)
  DISPATCH(8)
  DISPATCH(16)
#undef DISPATCH
  TORCH_CHECK(false, "queries per KV head must be 4, 8 or 16");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("flash_prefill", &flash_prefill, "sm_61 flash-style prefill attention");
}

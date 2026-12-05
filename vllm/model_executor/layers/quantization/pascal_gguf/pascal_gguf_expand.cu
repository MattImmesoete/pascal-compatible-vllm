// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Portions adapted from ggml (https://github.com/ggml-org/ggml), Copyright (c)
// 2023-2026 The ggml authors, MIT License; see NOTICE.

// Fused GGUF block expansion for routed experts (sm_61+). One thread decodes 4
// consecutive values of a [N, K] expert matrix (K-contiguous blocks) straight
// into the executor workspace.
//
// Block layouts, the IQ4 non-linear table (kvalues_iq4nl) and the IQ3_S grid
// follow ggml (ggml-common.h). Copyright (c) 2023-2026 The ggml authors, MIT
// License; tables/format definitions reproduced here under that license.
//
// Reconstruction is bit-identical to the PyTorch reference decoder (quants.py):
// fp32 scale = float(d_fp16) * integer, value = float(int8 code) * scale, then
// one rounding to the output dtype. Supported: Q8_0 (0), IQ4_NL (1), IQ4_XS
// (2), IQ3_S (3).
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

namespace {

constexpr int kThreads = 256;
__constant__ int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ float h2f(const uint8_t* p) {
  unsigned short u = (unsigned short)p[0] | ((unsigned short)p[1] << 8);
  return __half2float(__ushort_as_half(u));
}

template <typename T>
__device__ __forceinline__ void store4(T* out, float a, float b, float c,
                                       float d);
template <>
__device__ __forceinline__ void store4<float>(float* out, float a, float b,
                                              float c, float d) {
  *reinterpret_cast<float4*>(out) = make_float4(a, b, c, d);
}
template <>
__device__ __forceinline__ void store4<half>(half* out, float a, float b,
                                             float c, float d) {
  __half2 lo = __floats2half2_rn(a, b), hi = __floats2half2_rn(c, d);
  uint2 v;
  v.x = *reinterpret_cast<unsigned*>(&lo);
  v.y = *reinterpret_cast<unsigned*>(&hi);
  *reinterpret_cast<uint2*>(out) = v;
}

template <int QT, typename OutT>
__global__ void __launch_bounds__(kThreads)
    expand_kernel(const uint8_t* __restrict__ raw, long long expert_stride,
                  long long mat_offset, OutT* __restrict__ out,
                  long long out_expert_stride, long long quads,
                  const uint32_t* __restrict__ iq3s_grid_g,
                  const int* __restrict__ slots) {
  __shared__ uint32_t grid_s[512];
  if (QT == 3) {
    for (int i = threadIdx.x; i < 512; i += kThreads)
      grid_s[i] = iq3s_grid_g[i];
    __syncthreads();
  }
  const long long q = (long long)blockIdx.x * kThreads + threadIdx.x;
  if (q >= quads) return;
  const int e = blockIdx.y;
  const long long src = slots ? (long long)slots[e]
                              : (long long)e;  // cache slot of staged expert e
  const uint8_t* base = raw + src * expert_stride + mat_offset;
  OutT* dst = out + (long long)e * out_expert_stride;
  float v0, v1, v2, v3;
  if (QT == 0) {  // Q8_0: 34 B / 32 values
    const long long b = q >> 3;
    const int qq = (int)(q & 7);
    const uint8_t* blk = base + b * 34;
    const float d = h2f(blk);
    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2) + qq * 4;
    v0 = (float)qs[0] * d;
    v1 = (float)qs[1] * d;
    v2 = (float)qs[2] * d;
    v3 = (float)qs[3] * d;
  } else if (QT == 1) {  // IQ4_NL: 18 B / 32 values
    const long long b = q >> 3;
    const int qq = (int)(q & 7);
    const uint8_t* blk = base + b * 18;
    const float d = h2f(blk);
    const uint8_t* qs = blk + 2 + (qq & 3) * 4;
    const int sh = (qq >> 2) * 4;
    v0 = (float)kvalues_iq4nl[(qs[0] >> sh) & 15] * d;
    v1 = (float)kvalues_iq4nl[(qs[1] >> sh) & 15] * d;
    v2 = (float)kvalues_iq4nl[(qs[2] >> sh) & 15] * d;
    v3 = (float)kvalues_iq4nl[(qs[3] >> sh) & 15] * d;
  } else if (QT == 2) {  // IQ4_XS: 136 B / 256 values
    const long long b = q >> 6;
    const int qq = (int)(q & 63);
    const uint8_t* blk = base + b * 136;
    const float d = h2f(blk);
    const unsigned sh16 = (unsigned)blk[2] | ((unsigned)blk[3] << 8);
    const int sb = qq >> 3, r = qq & 7;
    const int ls = ((blk[4 + (sb >> 1)] >> (4 * (sb & 1))) & 15) |
                   (((sh16 >> (2 * sb)) & 3) << 4);
    const float sc = d * (float)(ls - 32);
    const uint8_t* qs = blk + 8 + sb * 16 + (r & 3) * 4;
    const int sh = (r >> 2) * 4;
    v0 = (float)kvalues_iq4nl[(qs[0] >> sh) & 15] * sc;
    v1 = (float)kvalues_iq4nl[(qs[1] >> sh) & 15] * sc;
    v2 = (float)kvalues_iq4nl[(qs[2] >> sh) & 15] * sc;
    v3 = (float)kvalues_iq4nl[(qs[3] >> sh) & 15] * sc;
  } else {  // IQ3_S: 110 B / 256 values
    const long long b = q >> 6;
    const int en = (int)(q & 63);  // grid entry within block
    const uint8_t* blk = base + b * 110;
    const float d = h2f(blk);
    const int sb = en >> 3;
    const int s4 = (blk[106 + (sb >> 1)] >> (4 * (sb & 1))) & 15;
    const float sc = d * (float)(1 + 2 * s4);
    const int idx =
        (int)blk[2 + en] | ((((int)blk[66 + (en >> 3)] >> (en & 7)) & 1) << 8);
    const uint32_t g = grid_s[idx];
    const int sg = (blk[74 + (en >> 1)] >> (4 * (en & 1))) & 15;
    v0 = (float)((sg & 1) ? -(int)(g & 255) : (int)(g & 255)) * sc;
    v1 =
        (float)((sg & 2) ? -(int)((g >> 8) & 255) : (int)((g >> 8) & 255)) * sc;
    v2 = (float)((sg & 4) ? -(int)((g >> 16) & 255) : (int)((g >> 16) & 255)) *
         sc;
    v3 = (float)((sg & 8) ? -(int)(g >> 24) : (int)(g >> 24)) * sc;
  }
  store4<OutT>(dst + q * 4, v0, v1, v2, v3);
}

template <int QT, typename OutT>
void launch(const at::Tensor& raw, long long expert_stride,
            long long mat_offset, at::Tensor& out, long long out_off,
            long long out_expert_stride, long long quads, int n_experts,
            const at::Tensor& grid, const int* slots) {
  dim3 g((unsigned)((quads + kThreads - 1) / kThreads), (unsigned)n_experts);
  expand_kernel<QT, OutT><<<g, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      raw.data_ptr<uint8_t>(), expert_stride, mat_offset,
      reinterpret_cast<OutT*>(out.data_ptr()) + out_off, out_expert_stride,
      quads, reinterpret_cast<const uint32_t*>(grid.data_ptr()), slots);
}

}  // namespace

// qtype: 0 Q8_0, 1 IQ4_NL, 2 IQ4_XS, 3 IQ3_S. `out` is the whole destination
// tensor (fp32/fp16); the matrix of expert e is written at out[out_off +
// e*out_expert_stride : + n*k].
void expand(const at::Tensor& raw, int64_t qtype, int64_t expert_stride,
            int64_t mat_offset, at::Tensor& out, int64_t out_off,
            int64_t out_expert_stride, int64_t n_experts, int64_t n, int64_t k,
            const at::Tensor& grid,
            const c10::optional<at::Tensor>& slots_opt) {
  TORCH_CHECK(raw.is_cuda() && out.is_cuda() && grid.is_cuda(),
              "tensors must be CUDA");
  TORCH_CHECK(raw.scalar_type() == at::kByte && raw.is_contiguous(),
              "raw must be contiguous uint8");
  TORCH_CHECK(out.is_contiguous(), "out must be contiguous");
  TORCH_CHECK(grid.scalar_type() == at::kInt && grid.numel() == 512,
              "grid must be int32[512]");
  TORCH_CHECK(qtype >= 0 && qtype <= 3, "unsupported qtype ", qtype);
  const int64_t bs[4] = {32, 32, 256, 256}, ts[4] = {34, 18, 136, 110};
  TORCH_CHECK(k % bs[qtype] == 0 && (n * k) % 4 == 0,
              "k must be a multiple of the block size");
  const int64_t mat_bytes = n * (k / bs[qtype]) * ts[qtype];
  TORCH_CHECK(n_experts >= 1 && mat_offset >= 0 &&
                  expert_stride >= mat_offset + mat_bytes,
              "expert layout does not contain the matrix");
  const int* slots = nullptr;
  if (slots_opt.has_value()) {  // cache mode: expert e lives at slot slots[e];
                                // the caller guarantees max slot fits raw
    const at::Tensor& st = *slots_opt;
    TORCH_CHECK(st.is_cuda() && st.scalar_type() == at::kInt &&
                    st.numel() == n_experts && st.is_contiguous(),
                "slots must be int32 [n_experts] on CUDA");
    TORCH_CHECK(raw.numel() >= expert_stride, "raw smaller than one slot");
    slots = st.data_ptr<int>();
  } else {
    TORCH_CHECK(
        (n_experts - 1) * expert_stride + mat_offset + mat_bytes <= raw.numel(),
        "raw buffer too small for ", n_experts, " experts");
  }
  TORCH_CHECK(
      out_off >= 0 && out_expert_stride >= n * k &&
          out_off + (n_experts - 1) * out_expert_stride + n * k <= out.numel(),
      "output buffer too small");
  const at::cuda::CUDAGuard guard(raw.device());
  const long long quads = n * k / 4;
  const bool f32 = out.scalar_type() == at::kFloat;
  TORCH_CHECK(f32 || out.scalar_type() == at::kHalf,
              "out must be float32 or float16");
#define L(QT)                                                                 \
  if (f32)                                                                    \
    launch<QT, float>(raw, expert_stride, mat_offset, out, out_off,           \
                      out_expert_stride, quads, (int)n_experts, grid, slots); \
  else                                                                        \
    launch<QT, half>(raw, expert_stride, mat_offset, out, out_off,            \
                     out_expert_stride, quads, (int)n_experts, grid, slots)
  switch (qtype) {
    case 0:
      L(0);
      break;
    case 1:
      L(1);
      break;
    case 2:
      L(2);
      break;
    case 3:
      L(3);
      break;
    default:
      TORCH_CHECK(false, "unsupported qtype ", qtype);
  }
#undef L
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("expand", &expand); }

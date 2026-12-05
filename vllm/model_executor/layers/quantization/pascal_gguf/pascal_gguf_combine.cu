// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// Legacy-order expert combine for the prefill path (opt-in
// PASCAL_GGUF_PREFILL_COMBINE=legacy).
//
// The per-chunk A3 executor accumulates, for every token, `out += z_c.sum(1)`
// chunk by chunk (chunks = consecutive groups of `workspace_experts` experts in
// ascending expert id), where z_c holds the product y * w (rounded as its own
// fp32 op) of the token's router slots that fall in chunk c and zeros
// elsewhere, and torch's reduction over the 10 router slots keeps 4 interleaved
// accumulators (slot j goes to accumulator j mod 4) that are combined as ((a0 +
// a1) + a2) + a3. This kernel reproduces exactly that association with
// separately rounded multiplies and adds (no FMA), so that with the same
// per-pair expert outputs (the A3 MMVQ kernel) the prefill path is
// bit-identical to the per-chunk path. The default fused combine
// (moe_combine_f32) sums all slots in slot order with fma and differs from it
// in the last bit.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <limits.h>

namespace {
__global__ void moe_combine_legacy_kernel(const float* __restrict__ y_all,
                                          const int* __restrict__ pos,
                                          const float* __restrict__ w,
                                          const int* __restrict__ cid,
                                          float* __restrict__ out, int k,
                                          int h) {
  const int t = blockIdx.x;
  int cids[16];
  for (int j = 0; j < k; j++)
    cids[j] = pos[t * k + j] >= 0 ? cid[t * k + j] : -1;
  for (int c = threadIdx.x; c < h; c += blockDim.x) {
    float acc = 0.f;
    int last = -1;
    for (;;) {
      int nxt = INT_MAX;
      for (int j = 0; j < k; j++)
        if (cids[j] > last && cids[j] < nxt) nxt = cids[j];
      if (nxt == INT_MAX) break;
      float v[4] = {0.f, 0.f, 0.f, 0.f};
      for (int j = 0; j < k; j++)
        if (cids[j] == nxt)
          v[j & 3] = __fadd_rn(
              v[j & 3], __fmul_rn(w[t * k + j],
                                  y_all[(long long)pos[t * k + j] * h + c]));
      acc = __fadd_rn(acc,
                      __fadd_rn(__fadd_rn(__fadd_rn(v[0], v[1]), v[2]), v[3]));
      last = nxt;
    }
    out[(long long)t * h + c] = acc;
  }
}

// Slot-order combine (PASCAL_GGUF_MOE_SLOT_COMBINE=1 with the MMVQ prefill
// kernel): bit-exact mirror of the executor's slot combine, out[t] = z[t,0];
// out[t] += z[t,j] for j = 1..k-1, with z[t,j] = w[t,j] * y[pos(t,j)] rounded
// as its own fp32 multiply and z = +0 for slots not routed here. A token's
// result depends only on its own slots (not on the other tokens' routing), and
// with the same per-pair expert outputs it equals the per-chunk path bit for
// bit.
__global__ void moe_combine_slot_kernel(const float* __restrict__ y_all,
                                        const int* __restrict__ pos,
                                        const float* __restrict__ w,
                                        float* __restrict__ out, int k, int h) {
  const int t = blockIdx.x;
  for (int c = threadIdx.x; c < h; c += blockDim.x) {
    const int p0 = pos[t * k];
    float acc =
        p0 >= 0 ? __fmul_rn(w[t * k], y_all[(long long)p0 * h + c]) : 0.f;
    for (int j = 1; j < k; j++) {
      const int p = pos[t * k + j];
      acc = __fadd_rn(
          acc,
          p >= 0 ? __fmul_rn(w[t * k + j], y_all[(long long)p * h + c]) : 0.f);
    }
    out[(long long)t * h + c] = acc;
  }
}
}  // namespace

void moe_combine_slot_f32(torch::Tensor y_all, torch::Tensor pos,
                          torch::Tensor w, torch::Tensor out) {
  TORCH_CHECK(
      y_all.dtype() == torch::kFloat32 && w.dtype() == torch::kFloat32 &&
          out.dtype() == torch::kFloat32 && pos.dtype() == torch::kInt32,
      "dtypes");
  TORCH_CHECK(y_all.is_contiguous() && w.is_contiguous() &&
                  out.is_contiguous() && pos.is_contiguous(),
              "contiguity");
  const int64_t t = out.size(0), h = out.size(1), k = w.size(1);
  TORCH_CHECK(k >= 1 && pos.numel() == t * k && y_all.size(1) == h, "shapes");
  const c10::cuda::CUDAGuard guard(out.device());
  moe_combine_slot_kernel<<<(unsigned)t, 256, 0,
                            c10::cuda::getCurrentCUDAStream()>>>(
      y_all.data_ptr<float>(), pos.data_ptr<int>(), w.data_ptr<float>(),
      out.data_ptr<float>(), (int)k, (int)h);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void moe_combine_legacy_f32(torch::Tensor y_all, torch::Tensor pos,
                            torch::Tensor w, torch::Tensor cid,
                            torch::Tensor out) {
  TORCH_CHECK(y_all.dtype() == torch::kFloat32 &&
                  w.dtype() == torch::kFloat32 &&
                  out.dtype() == torch::kFloat32 &&
                  pos.dtype() == torch::kInt32 && cid.dtype() == torch::kInt32,
              "dtypes");
  TORCH_CHECK(y_all.is_contiguous() && w.is_contiguous() &&
                  out.is_contiguous() && pos.is_contiguous() &&
                  cid.is_contiguous(),
              "contiguity");
  const int64_t t = out.size(0), h = out.size(1), k = w.size(1);
  TORCH_CHECK(k <= 16 && pos.numel() == t * k && cid.numel() == t * k &&
                  y_all.size(1) == h,
              "shapes");
  const c10::cuda::CUDAGuard guard(out.device());
  moe_combine_legacy_kernel<<<(unsigned)t, 256, 0,
                              c10::cuda::getCurrentCUDAStream()>>>(
      y_all.data_ptr<float>(), pos.data_ptr<int>(), w.data_ptr<float>(),
      cid.data_ptr<int>(), out.data_ptr<float>(), (int)k, (int)h);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("moe_combine_legacy_f32", &moe_combine_legacy_f32);
  m.def("moe_combine_slot_f32", &moe_combine_slot_f32);
}

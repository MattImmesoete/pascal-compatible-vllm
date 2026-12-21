// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>

namespace {
void check(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

uintptr_t pin(uintptr_t host, size_t bytes) {
  auto* p = reinterpret_cast<void*>(host);
  check(cudaHostRegister(p, bytes, cudaHostRegisterMapped));
  void* mapped;
  auto rc = cudaHostGetDevicePointer(&mapped, p, 0);
  if (rc != cudaSuccess) cudaHostUnregister(p);
  check(rc);
  return reinterpret_cast<uintptr_t>(mapped);
}

// A single writer owns each naturally aligned flag in mapped host memory.
// The peer can advance one barrier before we sample its flag. Unsigned
// subtraction handles wraparound. The epoch lives on device for graph replay.
__global__ void pascal_tp_barrier(volatile unsigned* flags, unsigned* epoch,
                                  int rank) {
  unsigned next = *epoch + 1;
  __threadfence_system();
  flags[rank * 32] = next;
  __threadfence_system();
  unsigned long long start = clock64();
  while (flags[(1 - rank) * 32] - next > 1u) {
    // Fail closed on a lost peer instead of spinning forever or returning
    // uninitialized data. About 20 seconds at 1.5 GHz.
    if (clock64() - start > 30000000000ULL) asm volatile("trap;");
  }
  __threadfence_system();
  *epoch = next;
}

__global__ void pascal_tp_sum(const uint4* x, uint4* y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint4 a = x[i], b = y[i];
  auto* lhs = reinterpret_cast<half*>(&a);
  auto* rhs = reinterpret_cast<half*>(&b);
#pragma unroll
  for (int j = 0; j < 8; ++j)
    lhs[j] = __float2half_rn(__half2float(lhs[j]) + __half2float(rhs[j]));
  y[i] = a;
}

void reduce(uintptr_t in, uintptr_t out, uintptr_t state, uintptr_t mapping,
            uintptr_t host, int rank, int n, int stride, uintptr_t stream) {
  if ((rank != 0 && rank != 1) || n <= 0 || n > stride)
    throw std::invalid_argument("Invalid TP2 buffer geometry");
  auto s = reinterpret_cast<cudaStream_t>(stream);
  auto* x = reinterpret_cast<uint4*>(in);
  auto* y = reinterpret_cast<uint4*>(out);
  auto* epoch = reinterpret_cast<unsigned*>(state);
  auto* data = reinterpret_cast<uint4*>(host + 256);
  auto* flags = reinterpret_cast<unsigned*>(mapping);
  // DMA both directions. The first barrier publishes the local copy and
  // the second protects the peer's read before the next reuse of this slot.
  check(cudaMemcpyAsync(data + rank * stride, x, n * sizeof(uint4),
                        cudaMemcpyDeviceToHost, s));
  pascal_tp_barrier<<<1, 1, 0, s>>>(flags, epoch, rank);
  check(cudaMemcpyAsync(y, data + (1 - rank) * stride, n * sizeof(uint4),
                        cudaMemcpyHostToDevice, s));
  pascal_tp_barrier<<<1, 1, 0, s>>>(flags, epoch, rank);
  pascal_tp_sum<<<(n + 255) / 256, 256, 0, s>>>(x, y, n);
  check(cudaGetLastError());
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pin", &pin);
  m.def("unpin", [](uintptr_t p) {
    check(cudaHostUnregister(reinterpret_cast<void*>(p)));
  });
  m.def("reduce", &reduce);
}

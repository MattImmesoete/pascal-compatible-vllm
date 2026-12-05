# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block decoders against independent references, on the host (no GPU).

* Torch IQ3_XXS decoder vs llama.cpp's own binary (``LIBGGML_BASE=/path/libggml-base.so``; skipped otherwise).
* The decode functions and the SiTU epilogue *as written in* ``pascal_gguf_mmvq.cu`` compiled with the host
  compiler (CUDA intrinsics shimmed) vs the torch reference, for every kernel qtype (int8 codes + scales for the
  int8-activation formats; fp32 values, bit for bit, for every format of the fp32 kernels).
"""

import ctypes
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import regex as re
import torch

import vllm.model_executor.layers.quantization.pascal_gguf as pkg
from vllm.model_executor.layers.quantization.pascal_gguf import quants as Q
from vllm.model_executor.layers.quantization.pascal_gguf.expand_cuda import (
    INT8_ACT_QTYPES,
    QTYPE_IDS,
)
from vllm.model_executor.layers.quantization.pascal_gguf.expert_store import (
    ExpertActivation,
)

from .gguf_synth import random_blocks

CU = Path(pkg.__file__).parent / "pascal_gguf_mmvq.cu"


def _all_pattern_blocks(rng, n=512):
    """IQ3_XXS blocks that cover every grid index, every 7-bit sign pattern in every slot, every scale nibble."""
    raw = random_blocks(rng, "IQ3_XXS", n)
    raw[:, 2:66] = (np.arange(n * 64) % 256).astype(np.uint8).reshape(n, 64)
    i = np.arange(n * 8, dtype=np.uint64)
    aux = (
        (i % 128)
        | (((i * 3 + 1) % 128) << 7)
        | (((i * 5 + 2) % 128) << 14)
        | (((i * 7 + 3) % 128) << 21)
        | ((i % 16) << 28)
    ).astype("<u4")
    raw[:, 66:98] = np.frombuffer(aux.tobytes(), np.uint8).reshape(n, 32)
    return raw


@pytest.mark.skipif(
    not os.environ.get("LIBGGML_BASE"),
    reason="set LIBGGML_BASE to llama.cpp's libggml-base.so",
)
def test_iq3_xxs_matches_llama_cpp():
    rng = np.random.default_rng(1)
    lib = ctypes.CDLL(os.environ["LIBGGML_BASE"])
    raw = np.concatenate(
        [_all_pattern_blocks(rng), random_blocks(rng, "IQ3_XXS", 4096)]
    )
    n = raw.shape[0]
    ref = np.full(n * 256, np.nan, np.float32)
    lib.dequantize_row_iq3_xxs(
        raw.ctypes.data_as(ctypes.c_void_p),
        ref.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_int64(n * 256),
    )
    got = Q.dequantize("IQ3_XXS", torch.from_numpy(raw)).numpy().reshape(-1)
    assert np.isfinite(ref).all()
    assert np.array_equal(got, ref)


_SHIM = r"""
#include <cstdint>
#include <cstring>
#include <cmath>
#define __device__
#define __forceinline__ inline
#define __constant__ static
#define __align__(n) __attribute__((aligned(n)))
#define __global__
#define __host__
static inline float __fmul_rn(float a, float b) { return a * b; }
static inline float __fadd_rn(float a, float b) { return a + b; }
static inline float __fsub_rn(float a, float b) { return a - b; }
struct int2 { int x, y; };
static inline int2 make_int2(int x, int y) { return int2{x, y}; }
typedef uint16_t __half;
static inline __half __ushort_as_half(unsigned short u) { return u; }
static inline float __half2float(__half h) {
  const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
  const float v = e == 0 ? std::ldexp((float)m, -24) : e == 31 ? INFINITY : std::ldexp((float)(m + 1024), e - 25);
  return s ? -v : v;
}
static inline int __popc(unsigned x) { return __builtin_popcount(x); }
static inline uint32_t __byte_perm(uint32_t a, uint32_t b, uint32_t s) {
  const uint64_t ab = ((uint64_t)b << 32) | a; uint32_t r = 0;
  for (int i = 0; i < 4; i++) { const int sel = (s >> (4 * i)) & 7; r |= (uint32_t)((ab >> (8 * sel)) & 255) << (8 * i); }
  return r;
}
static inline int __vcmpne4(unsigned a, unsigned b) {
  uint32_t r = 0; for (int i = 0; i < 4; i++) if (((a >> (8 * i)) & 255) != ((b >> (8 * i)) & 255)) r |= 255u << (8 * i);
  return (int)r;
}
static inline int __vsub4(unsigned a, unsigned b) {
  uint32_t r = 0; for (int i = 0; i < 4; i++) r |= (uint32_t)(((a >> (8 * i)) - (b >> (8 * i))) & 255) << (8 * i);
  return (int)r;
}
"""
_MAIN = r"""
extern "C" void decode_row(int qt, const uint8_t* row, int ngroups, const uint32_t* grid, int8_t* codes, float* sc) {
  for (int g = 0; g < ngroups; g++) {
    int w[8];
    const uint32_t* gr = qt == 4 ? grid + IQ3XXS_GRID_OFFSET : grid;   // as the kernels load their shared copy
    if (qt == 0) load_group<0>(row, g, gr, w, sc[g]);
    else if (qt == 1) load_group<1>(row, g, gr, w, sc[g]);
    else if (qt == 2) load_group<2>(row, g, gr, w, sc[g]);
    else if (qt == 3) load_group<3>(row, g, gr, w, sc[g]);
    else load_group<4>(row, g, gr, w, sc[g]);
    std::memcpy(codes + 32 * g, w, 32);
  }
}
extern "C" long long kernel_row_bytes(int qt, int k) {
  switch (qt) {
    case 0: return row_bytes<0>(k); case 1: return row_bytes<1>(k); case 2: return row_bytes<2>(k);
    case 3: return row_bytes<3>(k); case 4: return row_bytes<4>(k); case 5: return row_bytes<5>(k);
    case 6: return row_bytes<6>(k); case 7: return row_bytes<7>(k); case 8: return row_bytes<8>(k);
    case 9: return row_bytes<9>(k); case 10: return row_bytes<10>(k); default: return row_bytes<11>(k);
  }
}
// group_f32 as the fp32 kernels call it: factors * scale per group, written out as values
extern "C" void decode_row_f32(int qt, const uint8_t* row, int ngroups, const uint32_t* grid, float* out) {
  for (int g = 0; g < ngroups; g++) {
    float f[32], sc;
    const uint32_t* gr = qt == 4 ? grid + IQ3XXS_GRID_OFFSET : grid;
    switch (qt) {
      case 0: sc = group_f32<0>(row, g, gr, f); break; case 1: sc = group_f32<1>(row, g, gr, f); break;
      case 2: sc = group_f32<2>(row, g, gr, f); break; case 3: sc = group_f32<3>(row, g, gr, f); break;
      case 4: sc = group_f32<4>(row, g, gr, f); break; case 5: sc = group_f32<5>(row, g, gr, f); break;
      case 6: sc = group_f32<6>(row, g, gr, f); break; case 7: sc = group_f32<7>(row, g, gr, f); break;
      case 8: sc = group_f32<8>(row, g, gr, f); break; case 9: sc = group_f32<9>(row, g, gr, f); break;
      case 10: sc = group_f32<10>(row, g, gr, f); break; default: sc = group_f32<11>(row, g, gr, f);
    }
    for (int i = 0; i < 32; i++) out[32 * g + i] = f[i] * sc;
  }
}
extern "C" void situ(int n, const float* g, const float* u, float beta, float lbeta, float* out) {
  for (int i = 0; i < n; i++) out[i] = situ_pair(g[i], u[i], beta, lbeta);
}
"""


@pytest.fixture(scope="module")
def host_kernel(tmp_path_factory):
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("no host C++ compiler")
    src = CU.read_text()
    start = src.index("__constant__ __align__(16) int8_t kv[16]")
    end = src.index("// x_q: int8 [T, K]")
    body = src[start:end]
    assert "group_iq3_xxs" in body and "situ_pair" in body
    d = tmp_path_factory.mktemp("hostk")
    cpp, so = d / "k.cpp", d / "k.so"
    cpp.write_text(_SHIM + body + _MAIN)
    subprocess.run(
        [
            str(gxx),
            "-std=c++17",
            "-O1",
            "-shared",
            "-fPIC",
            "-fno-strict-aliasing",
            "-ffp-contract=off",
            "-o",
            str(so),
            str(cpp),
        ],
        check=True,
        capture_output=True,
    )
    return ctypes.CDLL(str(so))


@pytest.mark.parametrize("qtype", ["Q8_0", "IQ4_NL", "IQ4_XS", "IQ3_S", "IQ3_XXS"])
def test_kernel_decode_source_matches_torch(host_kernel, qtype):
    from vllm.model_executor.layers.quantization.pascal_gguf.mmvq_cuda import _grid

    rng = np.random.default_rng(2 + QTYPE_IDS[qtype])
    raw = (
        _all_pattern_blocks(rng)
        if qtype == "IQ3_XXS"
        else random_blocks(rng, qtype, 600)
    )
    fmt = Q.FORMATS[qtype]
    k = raw.shape[0] * fmt.block_size
    host_kernel.kernel_row_bytes.restype = ctypes.c_longlong
    assert host_kernel.kernel_row_bytes(QTYPE_IDS[qtype], k) == raw.size
    grid = _grid(torch.device("cpu")).numpy()
    codes = np.zeros(k, np.int8)
    sc = np.full(k // 32, np.nan, np.float32)
    p = lambda a: a.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
    host_kernel.decode_row(QTYPE_IDS[qtype], p(raw), k // 32, p(grid), p(codes), p(sc))
    ref_codes, ref_sc = Q.decode_groups(qtype, torch.from_numpy(raw))
    assert np.array_equal(codes, ref_codes.numpy().reshape(-1))
    assert np.array_equal(sc, ref_sc.numpy().reshape(-1))


@pytest.mark.parametrize("qtype", sorted(QTYPE_IDS, key=QTYPE_IDS.get))
def test_kernel_fp32_decode_source_matches_dequantize(host_kernel, qtype):
    """The fp32 kernels' group decode (factor * scale) equals quants.dequantize bit for bit, every format."""
    from vllm.model_executor.layers.quantization.pascal_gguf.mmvq_cuda import _grid

    rng = np.random.default_rng(20 + QTYPE_IDS[qtype])
    raw = (
        _all_pattern_blocks(rng)
        if qtype == "IQ3_XXS"
        else random_blocks(rng, qtype, 600)
    )
    k = raw.shape[0] * Q.FORMATS[qtype].block_size
    host_kernel.kernel_row_bytes.restype = ctypes.c_longlong
    assert host_kernel.kernel_row_bytes(QTYPE_IDS[qtype], k) == raw.size
    grid = _grid(torch.device("cpu")).numpy()
    out = np.full(k, np.nan, np.float32)
    p = lambda a: a.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
    host_kernel.decode_row_f32(QTYPE_IDS[qtype], p(raw), k // 32, p(grid), p(out))
    ref = Q.dequantize(qtype, torch.from_numpy(raw)).numpy().reshape(-1)
    assert np.isfinite(ref).all()
    assert np.array_equal(out.view(np.int32), ref.view(np.int32))


def test_kernel_situ_source_matches_reference(host_kernel):
    rng = np.random.default_rng(7)
    g = np.concatenate(
        [rng.normal(0, 6, 20000), [0.0, 1e-8, -1e-8, 90.0, -90.0, 1e4, -1e4]]
    ).astype(np.float32)
    u = np.concatenate(
        [rng.normal(0, 40, 20000), [0.0, 1e-8, -1e-8, 900.0, -900.0, -1e4, 1e4]]
    ).astype(np.float32)
    p = lambda a: a.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
    for beta, lbeta in ((4.0, 25.0), (1.0, -1.0)):
        out = np.empty_like(g)
        host_kernel.situ(
            g.size, p(g), p(u), ctypes.c_float(beta), ctypes.c_float(lbeta), p(out)
        )
        act = ExpertActivation("situ", beta, lbeta)
        ref = act.apply(torch.from_numpy(g), torch.from_numpy(u)).numpy()
        np.testing.assert_allclose(out, ref, rtol=2e-6, atol=1e-6)
        from vllm.model_executor.layers.activation import SituAndMul

        cfg = SimpleNamespace(beta=beta, linear_beta=None if lbeta <= 0 else lbeta)
        vref = SituAndMul.forward_native(
            cfg, torch.from_numpy(np.concatenate([g, u])).unsqueeze(0)
        ).numpy()[0]
        np.testing.assert_allclose(out, vref, rtol=2e-6, atol=1e-6)


def _qtype_switches(text: str) -> list[tuple[list[int], str]]:
    """(case ids, default clause) of every ``switch (qtype)``, single- or multi-line."""
    out = []
    for m in re.finditer(r"switch \(qtype\) \{(.*?)default:(.*?)\}", text, re.DOTALL):
        out.append(
            (sorted(int(x) for x in re.findall(r"case (\d+):", m.group(1))), m.group(2))
        )
    return out


def test_every_kernel_dispatch_lists_each_qtype():
    """No dispatch switch may fall through to a format: each lists its ids and refuses the rest."""
    int8_ids = sorted(QTYPE_IDS[q] for q in INT8_ACT_QTYPES)
    all_ids = sorted(QTYPE_IDS.values())
    for name, allowed in (
        ("pascal_gguf_mmvq.cu", (int8_ids, all_ids)),
        ("pascal_gguf_gemm.cu", ([0, 1, 2, 3],)),
        ("pascal_gguf_expand.cu", ([0, 1, 2, 3],)),
    ):
        switches = _qtype_switches((CU.parent / name).read_text())
        assert switches, name
        for ids, default in switches:
            assert ids in allowed, (name, ids)
            assert "TORCH_CHECK(false" in default, (name, ids)
    # exactly one int8-activation dispatch (mmvq); every fp32 dispatch covers every format
    mm = _qtype_switches(CU.read_text())
    assert sum(ids == int8_ids for ids, _ in mm) == 1
    assert sum(ids == all_ids for ids, _ in mm) == 3

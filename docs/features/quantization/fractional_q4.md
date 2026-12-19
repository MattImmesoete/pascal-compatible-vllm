# Fractional-zero-point INT4 (`fractional_q4`)

`fractional_q4` loads 4-bit checkpoints whose weights were trained with quantization-aware training and whose
zero points are fractional, such as Meta's `Muse-Glimmer-1.5-30B-INT4`. The method is selected by the checkpoint's
`quantization_config`, so `vllm serve <model>` needs no `--quantization` flag.

## Format

Every quantized module (all linear layers, the input embedding and the output head) stores three tensors:

| Tensor | Type | Shape | Meaning |
| --- | --- | --- | --- |
| `<module>.weight_packed` | `uint8` | `[N, K / 2]` | two 4-bit codes per byte, the even column in the low nibble |
| `<module>.weight_scale` | `float16` | `[N, K / G]` | scale per group of `G` input columns |
| `<module>.weight_offset` | `float16` | `[N, K / G]` | fractional zero point, added before the scale |

The weight is `w = (q + offset) * scale` with `q` in `[0, 15]`; `G` is 32, 64, 128 or 256 (256 for Muse Glimmer).
An integer zero point `z` is `offset = -z`, and a GGUF `Q4_1` minimum `m` is `offset = m / scale`.

A layer is quantized exactly when its checkpoint holds `<module>.weight_packed`; everything else (norms, the draft
models' convolutions, a vision tower) stays dense. Embeddings are dequantized one looked-up row at a time.

## Activations: W4A8 or W4A16

Models trained for this scheme also quantize the input of every quantized linear layer to dynamic per-token symmetric
int8 (`scale = fp16(max(|x|) / 127)`, round to nearest even, clamp to `[-127, 127]`). The checkpoint declares it in
`qat_quantization_spec.json`, and `activation_scheme` follows that file:

| `activation_scheme` | Meaning |
| --- | --- |
| unset (default) | `int8_dynamic` when the checkpoint's spec says so, `none` when it has no spec file (the draft models) |
| `int8_dynamic` | W4A8, the trained recipe |
| `none` | W4A16: weight-only, activations stay fp16 / bf16 |

Set it with `--hf-overrides '{"quantization_config": {"quant_method": "fractional_q4", "bits": 4, "group_size": 256,
"format": "packed", "activation_scheme": "none"}}'`. When no W4A8 kernel exists for the device, W4A8 layers fall back to
W4A16 and say so in the log.

## Kernels

The kernels live in `vllm/model_executor/kernels/linear/affine_w4/` and work on the format above for any model, not
only Muse Glimmer. `VLLM_DISABLED_KERNELS` (class names) removes one from the selection.

| Kernel | Activations | Devices | Notes |
| --- | --- | --- | --- |
| `PascalDP4AW4A8LinearKernel` | int8 | compute capability 6.1 up to 8.0 | DP4A int8 dot products with an exact int32 sum per group, folded into fp32 once per group; CUDA, built just in time (`nvcc` required) |
| `TritonW4A16AffineLinearKernel` | fp16 / bf16 | any Triton device | dequantizes inside the GEMM; multiplies in fp32 below compute capability 7.0, where fp16 runs at a fraction of the fp32 rate |

The DP4A kernel interleaves the codes into tiles of 32 output rows when the weights are loaded, runs a warp-per-tile
GEMV for one to eight tokens and a shared-memory tile kernel above that (16, 32 or 64 tokens per tile). Its result
equals a float64 evaluation of `y = sa * sum_g scale_g * (dot_g + offset_g * sum_g(qa))` to fp16 rounding
(`tests/kernels/quantization/test_affine_w4.py`).

## Draft models

The `DFlash-2` drafter that ships with Muse Glimmer (`...-INT4-assistant`) is trained W4A16 and keeps its
convolutions and selector dense; both follow from the rules above. A draft model borrows the target's embedding and
output head, so its own copies, which the checkpoint lacks, are created as small packed placeholders instead of
vocabulary-by-hidden fp16 matrices (2.5 GiB each for Muse Glimmer).

```bash
vllm serve meta-models/Muse-Glimmer-1.5-30B-INT4 \
    --speculative-config '{"method": "dflash", "model": "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant", "num_speculative_tokens": 15}'
```

## Vision tower

The checkpoint ships the vision tower packed (4-bit with a minimum, group 32, or int8 with a scale, group 32). The tower
is dense in vLLM: its tensors are expanded to fp32 while loading and then stored in the model dtype. That costs about
3.6 GiB in fp16; `--language-model-only` skips it.

## Limitations

* Tensor parallelism needs `K / tp` to be a multiple of the group size (256 for Muse Glimmer).
* The DP4A kernel needs `K` divisible by 64 and by the group size, and a CUDA toolkit for the first launch.
* Only fp16 is produced by the DP4A kernel; bf16 activations are converted back to bf16 after the GEMM.

On Pascal cards see [Muse Glimmer on Pascal](../pascal_muse_glimmer.md).

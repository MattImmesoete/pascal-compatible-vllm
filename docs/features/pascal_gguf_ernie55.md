# ERNIE 5.5 Flash on Pascal GPUs (GGUF, streamed experts)

This page covers serving **ERNIE-5.5-Flash-Preview** (a 43-layer, 512-expert mixture-of-experts model with sparse and
compressed attention) from a quantized GGUF file on NVIDIA **Pascal** cards (compute capability 6.1: Tesla P40, GTX 10-series,
Titan Xp), alone or mixed with newer cards. The reference setup is two Tesla P40 (24 GB) and one RTX 3090 (24 GB) in
pipeline parallel; the checkpoint is the 109 GiB `IQ3_XXS` GGUF.

Status: **experimental**. Output is validated against a llama.cpp reference (see [Correctness](#correctness)). This has been
tested on one hardware configuration only: two Tesla P40 and one RTX 3090 in pipeline parallel (see
[Requirements and limits](#requirements-and-limits)). Other card combinations are untested.

## Launch

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
vllm serve /path/ERNIE-5.5-Flash-Preview-IQ3_XXS-00001-of-00005.gguf \
    --tokenizer baidu/ERNIE-5.5-Flash-Preview \
    --pipeline-parallel-size 3 --max-model-len 16384 \
    --reasoning-parser ernie5 --tool-call-parser ernie5 --enable-auto-tool-choice
```

As with any GGUF in vLLM, the model is the first shard of the GGUF and `--tokenizer` is the base model (a Hugging Face
repo id or a local download of it). The weights and the model configuration come from the GGUF; the tokenizer, the
generation defaults (`generation_config.json`) and the served name come from the arguments. No file needs editing and
no remote code runs: chat prompts are rendered with ERNIE's own Python chat protocol (vendored from the model
repository), so a control marker typed inside a message stays text. `--chat-template` replaces it with a Jinja template.

`--reasoning-parser ernie5` moves the `<ernie:think>` block into `reasoning` (not `content`); `enable_thinking: false` in `chat_template_kwargs` turns thinking off. `--tool-call-parser ernie5` with `--enable-auto-tool-choice` returns `<ernie:tool_call>` output as OpenAI tool calls (arguments coerced by the tool schema). Both parsers are adapted from Baidu's vLLM-ERNIE plugin (Apache-2.0). The parser flags are optional: without them the raw text, including the think block, is returned in `content`.

Nothing else is needed: the engine arguments and the variables below are the **defaults for `ernie5_5` GGUF files**. A
default is only applied when the argument or variable is not already set, so any of them can be overridden. Other
architectures served by the same loader (the Qwen models) are not affected by these defaults.

Start-up reads the whole expert set once (4-7 minutes) into device slots and pinned host memory (it checks first that the host has the RAM and says so if not); it is then never read from
disk again. Expect about 63 GiB of **pinned host RAM** across the three stages (more than the stages' device slots hold).

### Engine arguments set by default

| Argument | Default | Why |
| --- | --- | --- |
| `--enable-prefix-caching` | off | Not supported by this path's compressed and sparse attention caches. |
| `--max-num-batched-tokens` | 512 | Prefill chunk. 512 pipelines best over three stages and fits a 24 GB card's activation peak; 1024 and 2048 measured slower (16.6 s and 20.8 s vs 13.1 s for 2,048 tokens). |
| `--compilation-config` | `{"mode": "NONE", "cudagraph_mode": "FULL_DECODE_ONLY"}` | Decode runs as CUDA graphs broken at the host-driven expert call, which `torch.compile` cannot trace. |
| `NCCL_P2P_DISABLE` | 1 when a Pascal card is in a multi-GPU run | Peer-to-peer copies between P40s return zeros; communication goes through host memory. |

### Set by the user

| Setting | Why |
| --- | --- |
| `CUDA_DEVICE_ORDER=PCI_BUS_ID` | Keeps `CUDA_VISIBLE_DEVICES` and `nvidia-smi` numbering equal on mixed-GPU hosts (torch otherwise orders fastest-first; vLLM warns when it is unset). |
| `VLLM_PP_LAYER_PARTITION` | Optional, e.g. `11,16,16`: layers per stage (default: even split). Give fewer layers to a card on a narrower PCIe slot. Moving another layer to the 3090 gained 4% prefill but cost 6% 8-request decode and its last bytes of memory: not recommended. |

## Defaults for ERNIE 5.5

`python -m vllm.model_executor.layers.quantization.pascal_gguf.defaults` prints this table.

| Variable | Default | Meaning / when to change |
| --- | --- | --- |
| `PASCAL_GGUF_RESIDENCY` | `swap` | Every expert lives **once**, in a device slot or a pinned host slot, and moves by use frequency. `host_backed` keeps all experts in the page cache and caches copies on the device; it needs the 109 GiB of experts to stay cached (otherwise it re-reads the disk). Measured against it, swap prefill takes 32-38% less time and 8-request decode runs 45-62% faster; one-request decode is about equal. |
| `PASCAL_GGUF_CACHE_SLOTS` | `auto` | Expert slots per layer, per card. `auto` fills the card's free memory after reserving the KV cache, the staging buffers and a headroom. A number, or `a,b,c` (one per CUDA device), fixes it. On the reference host `auto` chooses 302 / 187 / 160 with `--kv-cache-memory-bytes 1073741824` (offline-harness hand tuning, which captures far fewer graphs: 330 / 192 / 184), and 264 / 158 / 145 with the default `--gpu-memory-utilization 0.92` (about 29k tokens of KV), because vLLM then budgets the whole card, activation peak and CUDA graphs included; raise the utilization or give an explicit KV size to hold more experts. |
| `PASCAL_GGUF_KV_RESERVE_MIB` | the `--kv-cache-memory-bytes` value, else 1280 | KV memory that `auto` leaves free. |
| `PASCAL_GGUF_HEADROOM_MIB` | 2048; 3072 with `--kv-cache-memory-bytes` | Memory `auto` leaves for activations, CUDA graphs and allocator fragmentation. With an explicit KV size vLLM skips its own memory profiling, and the server's graphs for every decode batch size take about 2 GiB per stage, so the default is higher. Raise it for larger `--max-num-batched-tokens`, or if a start-up fails with `CUDA error: out of memory` during graph capture. |
| `PASCAL_GGUF_SWAP_PROFILE` | packaged file | Routing counts that choose which experts start on the device (`profiles/ernie5_5_routing_counts.json`). Own file: `{"counts": {"<layer>": [512 ints]}}`. Without it the lowest expert ids start resident and decode runs about 11% slower until traffic adapts. Affects speed only. |
| `PASCAL_GGUF_CACHE_PRELOAD` | `1` | Fill the slots at start-up. |
| `PASCAL_GGUF_SKIP_HOST_CHECK` | unset | Start-up refuses to run when a stage's pinned host memory exceeds the available RAM (leaving 2 GiB); `1` tries anyway. |
| `PASCAL_GGUF_EXPAND` | `mmvq` | Experts are computed straight from their quantized bytes. |
| `PASCAL_GGUF_A2_PREC` | `f32` | fp32 activations times int8 weight codes: exact reference arithmetic. `q8` quantizes the activations (faster, not exact). |
| `PASCAL_GGUF_MOE_SLOT_COMBINE` | `1` | Each token's expert outputs are summed in fixed router-slot order, so a token's result does not depend on which other requests share the batch. |
| `PASCAL_GGUF_COPY_MODE` | `torch` | Host to pinned copies through torch. |
| `PASCAL_GGUF_SEGMENTED_GRAPH` | `1` | Decode runs as CUDA graphs broken at the host-driven expert call and the sparse attention. |
| `VLLM_DISABLE_SHARED_EXPERTS_STREAM` | `1` | A side-stream fork cannot span a graph break. |
| `VLLM_USE_FLASHINFER_SAMPLER` | `0` | FlashInfer does not run on this hardware. |

## Other switches

Defaults are shown; all are optional.

### Swap residency

| Variable | Default | |
| --- | --- | --- |
| `PASCAL_GGUF_SWAP_POLICY` | `heat` | Which resident to evict: `heat` promotes a missed expert only if it is used more than the coldest resident (halved every 64 calls); `lru` promotes every miss (more host traffic; slower in the routing replay). |
| `PASCAL_GGUF_SWAP_WRITEBACK` | `async` | Promoted experts load into spare slots and victims are written back on a copy stream. `sync` writes back first, in the call's stream (no spare slots). |
| `PASCAL_GGUF_SWAP_OVERLAP` | `1` | Prompt chunks copy missed experts on a second stream while resident experts compute (-11% prefill, -11% batched decode wall). `0` disables. |
| `PASCAL_GGUF_SWAP_OVERLAP_MIN_T` | `2` | Calls with fewer tokens skip the overlap (it costs a single decode token 14%). |
| `PASCAL_GGUF_SWAP_PREFETCH` | `0` | Experimental: copies a predicted set of next-layer experts ahead of time. Measured no gain on this hardware; may help with faster host links. |

### Compute paths

All bit-identical to each other unless noted.

| Variable | Default | |
| --- | --- | --- |
| `PASCAL_GGUF_DENSE_QUANT` | `1` | Q8_0 dense matrices stay int8 (about 0.8 GiB less per stage). `0` loads fp16. |
| `PASCAL_GGUF_EXPERT_TILED` / `_TILED_MIN` | `1` / `8` | Activation-tiled expert kernel for calls with at least 8 tokens per expert. |
| `PASCAL_GGUF_EXPERT_SMALLT` | `1` | Small-token expert kernel for non-Pascal cards (the 3090). |
| `PASCAL_GGUF_MOE_FUSED`, `_FUSED_BYPASS` | `1` | One launch pair per call instead of per 8-expert chunk. |
| `PASCAL_GGUF_PREFILL_KERNEL` | unset | Older opt-in prefill path (`mmvq`/`gemm`); not compatible with swap residency. |
| `PASCAL_F32_WEIGHT_CACHE` | `auto` | Keeps fp32 copies of the compressor and kv_b weights that attention otherwise re-converts every step. `auto`: on cards below compute capability 8.0 (about 3% decode); `1` always (runs a 24 GB 3090 out of memory); `0` never. |

**Alternative residency (device-only, no host round trip)**: `PASCAL_GGUF_FULL_RESIDENT=1` (all experts on the device) and
`PASCAL_GGUF_STATIC_RESIDENT=1` (+ `_PROFILE`) keep a fixed expert set and read the rest zero-copy. Static placement measured slower than swap.

**Diagnostics**: `PASCAL_GGUF_PHASE_TIMING=1` (synchronizes every chunk, slow), `PASCAL_GGUF_STAGE_ATTR=1` (copy attribution),
`PASCAL_GGUF_TRACE_IDS`, `PASCAL_GGUF_TRACE_X`, `PASCAL_GGUF_LEDGER=path` (load report), `PASCAL_GGUF_DIAG_SKIP_EXPERTS` / `_SKIP_PLE`
(timing only, outputs are wrong).

## Performance

Reference host (2x P40 + RTX 3090, PP=3, quiet host), defaults only:

| | |
| --- | --- |
| Prefill, 2,048-token prompt | 13.1 s (156 tokens/s) |
| Decode, 1 request | 7.4-7.9 tokens/s |
| Decode, 8 concurrent requests | about 23 tokens/s aggregate |

Decode is bound by host round trips per layer and by the serial pipeline (one request cannot overlap stages); prefill by the
expert kernels (about 14% of fp32 peak) and by expert traffic over PCIe. Measured negative results: prefetching, larger prefill chunks, fewer concurrent sequences, pinned dispatch-table uploads,
a different layer partition.

## Correctness

Greedy output on the 24-token reference prompt equals llama.cpp's; teacher-forced negative log-likelihood on a 2.5k-token text is
1.5873 (reference 1.5907; mean per-token log-probability difference 0.021, maximum 0.31); batched and solo runs agree. The default
and non-default expert paths are bit-identical to each other where stated; the differences from the reference come from fp32
summation order.

## Requirements and limits

* Tested only on 2x Tesla P40 + 1x RTX 3090 with 121 GB of host RAM. Two P40s alone, one card, two 3090s and other mixes were not run.
* 3 GPUs with about 24 GB each (or fewer cards with fewer layers resident: `auto` then holds fewer experts per layer, which lowers speed, not correctness); about 63 GiB pinned host RAM for the reference split; 109 GiB of disk read once at start-up.
* Maximum context is bounded by the KV cache you leave (`--kv-cache-memory-bytes`) and by the 3090's free memory for long-prompt activations.
* Build: `TORCH_CUDA_ARCH_LIST` must contain `6.1` for Pascal cards (`"6.1"` alone for a Pascal-only host); other
  architectures can be added for the other cards. Only `"6.1;8.6"` (P40 + RTX 3090) was tested. The Pascal kernels of
  this path compile on first use for the card they run on, whatever the list. A build that targets 6.x leaves out
  FlashAttention 2/3 (they cannot be compiled for 6.x), so newer cards in that build use another attention backend.
  vLLM's build drops 6.x targets with CUDA 12.8 and later: use a CUDA 12 toolkit below 12.8 (tested: 12.4 with torch
  2.13.0+cu126).
* Measured context: a 36k-token prompt served with `--max-model-len 65536`; longer prompts were not run.
* Quantizations other than the `IQ3_XXS` file were not validated.
* Qwen4-35B-A3B is served by the same path: see [Qwen4 on Pascal](pascal_gguf_qwen4.md).

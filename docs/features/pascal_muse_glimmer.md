# Muse Glimmer 1.5 on Pascal GPUs (INT4, W4A8)

This page covers serving **Muse Glimmer 1.5 30B** (a dense 52-layer multimodal model: three sliding-window layers of 2,048
tokens, then one global layer, 32 query heads over 2 KV heads) from Meta's quantization-aware-trained
[INT4 safetensors](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) on NVIDIA **Pascal** cards (compute
capability 6.1: Tesla P40, Titan Xp, GTX 10-series). Installation: [Pascal install](pascal_install.md). The weight format
and kernels are described in [Fractional-zero-point INT4](quantization/fractional_q4.md).

Status: **experimental**. Tested on one Tesla P40 and on two Tesla P40 (pipeline parallel) with text and image input;
video, tensor parallelism and other cards were not run.

## Launch

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export VLLM_USE_FLASHINFER_SAMPLER=0   # optional: silences the "FlashInfer is not installed" warning
export PASCAL_ATTN_FLASH_PREFILL=1     # register-tiled prefill attention (see below)
# one 24 GB card, text only
vllm serve /path/Muse-Glimmer-1.5-30B-INT4 --language-model-only \
    --max-model-len 1000000 --max-num-batched-tokens 512 \
    --kv-cache-dtype int4_per_token_head --kv-cache-dtype-skip-layers sliding_window \
    --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}'
# two 24 GB cards
NCCL_P2P_DISABLE=1 vllm serve /path/Muse-Glimmer-1.5-30B-INT4 -pp 2 \
    --max-model-len 1000000 --max-num-batched-tokens 512 \
    --kv-cache-dtype int4_per_token_head --kv-cache-dtype-skip-layers sliding_window \
    --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}'
```

* The checkpoint is bfloat16, which Pascal does not have, so vLLM picks fp16. The model runs in fp16 without overflow on
  everything tested (wikitext-2, pass-key retrieval up to 64k tokens, chat, tool calls and images).
* The first launch compiles the DP4A kernels with `nvcc` (about a minute); the build is cached.
* `NCCL_P2P_DISABLE=1`: peer-to-peer copies between P40s return zeros. Pipeline parallelism does not speed up one request;
  it doubles the KV-cache pool and lifts throughput at 8 or more concurrent requests.
* `--language-model-only` leaves out the vision tower (3.6 GiB in fp16). Without it the tower is loaded and images work:
  pass `--limit-mm-per-prompt '{"image": 4, "video": 0}'` and an `--mm-processor-kwargs` size cap as in
  [Qwen4 on Pascal](pascal_gguf_qwen4.md#image-input).
* `PASCAL_ATTN_FLASH_PREFILL=1` (opt-in, exact sm_61 only) runs prefill attention in a register-tiled CUDA kernel for the
  fp16, int8 and int4 caches: 2.6 to 4.3x faster attention than the Triton kernel, so a 2,048-token prefill is 38% faster
  and a 16k one 40%. Calls it does not cover (ALiBi, soft-capping, other cache formats, ...) use the general kernel.
* `--kv-cache-dtype int4_per_token_head --kv-cache-dtype-skip-layers sliding_window` stores the 13 global layers' keys and
  values as 4-bit (rotated, one scale and zero point per token and head) and leaves the 39 window layers in fp16, which is
  the layout Meta trained for. It costs no measurable accuracy and no speed, and one P40 then holds 2.3 million tokens
  of KV cache (see [Memory](#memory)). `int8_per_token_head` is the milder alternative.
* Speculative decoding with Meta's DFlash-2 drafter (1.8 GiB on top of the 13.8 GiB of weights), best for a single
  stream: `--speculative-config '{"method": "dflash", "model": "/path/Muse-Glimmer-1.5-30B-INT4-assistant",
  "num_speculative_tokens": 3}'` (see [Speed](#speed) for other values and for batches).
* Use Meta's sampling settings (`temperature 1.0, top_p 0.95, top_k 64`), and `--reasoning-parser muse_glimmer
  --tool-call-parser muse_glimmer --enable-auto-tool-choice` for the chat features. The chat template needs
  `--chat-template-content-format openai`, which vLLM now detects by itself.

## Memory

| One 24 GB P40, `--gpu-memory-utilization 0.92` | |
| --- | --- |
| weights, language model only | 13.8 GiB |
| weights with the vision tower | 17.6 GiB |
| DFlash-2 drafter | about 1.8 GiB |
| KV cache left | 7.6 GiB |

Capacity depends on what has to fit, because the 39 window layers hold at most 2,048 tokens per request and only the 13
global layers grow with the context. Tokens of KV cache vLLM reports with `--max-model-len 1000000`, one P40:

| KV cache | Tokens | Requests of 1M tokens |
| --- | --- | --- |
| fp16 | does not start (needs 12.5 GiB) | |
| int8 on the global layers | 1,195,670 | 1.20 |
| int4 on the global layers | 2,279,560 | 2.28 |
| int4 on all layers | 2,342,332 | 2.34 |

With 2,048-token requests and fp16 the pool is 188,774 tokens as vLLM counts them (366,108 with int8). On two cards the
weights split evenly (7.7 GiB each) and the pool is 897,841 tokens.

## Accuracy

Perplexity on wikitext-2 (test, raw; 16 chunks of 2,048 tokens), P40, same prompts for every row:

| Configuration | Perplexity | NLL per token |
| --- | --- | --- |
| W4A16 (weight-only, fp32 multiply) | 6.758 | 1.9107 |
| W4A8, the trained recipe (default) | 6.824 | 1.9204 |
| W4A8 with `--kv-cache-dtype int8_per_token_head` | 6.840 | 1.9228 |
| W4A8, int8 KV on the global layers only | 6.838 | 1.9224 |
| W4A8, int4 KV on all layers | 6.892 | 1.9303 |
| W4A8, int4 KV on the global layers only (recommended) | 6.836 | 1.9223 |

The int8 activations cost +0.010 nats per token. Rerunning W4A8 after any change of arithmetic order moves it by about
+-0.003 nats (the int8 rounding amplifies single-ulp differences), so the three KV rows that sit at 6.836 to 6.840 are
indistinguishable from the fp16 cache; only quantizing the window layers too, with int4, costs something (+0.05). The DP4A
kernels agree with a float64 evaluation of the same recipe to fp16 rounding (unit tests). Pass-key retrieval (a five-digit
key placed at 10%, 50% and 90% depth of a wikitext prompt) found the key in 9 of 9 prompts at 8k, 16k and 32k tokens with
the fp16 and with the int8 cache, and in 9 of 9 at 16k, 32k and 64k with the int4-global cache.

## Speed

Tesla P40s at their full 250 W limit, CUDA graphs for decode, `PASCAL_ATTN_FLASH_PREFILL=1`, 128-token prompts, 64
generated tokens; tokens/s summed over the requests, with the 128-token prefills included in the time:

| Concurrent requests | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| one P40, fp16 KV cache | 17.7 | 32.2 | 50.2 | 73.8 | 89.9 | 111.9 | |
| one P40, int4 KV on the global layers | 16.9 | 29.6 | 48.4 | 71.7 | 87.8 | 109.9 | |
| two P40 (`-pp 2`), int4 KV on the global layers | 16.8 | 30.5 | 48.1 | 83.0 | 126.7 | 159.7 | 203.4 |

Prefill of a 2,048-token prompt: 423 tokens/s on one card with the fp16 cache, 419 with the int4-global one, 659 on two
cards; a 16k prompt in 2,048-token chunks still runs at about 360 tokens/s on one card. For comparison, the same model
before the fused norms and the new attention kernel prefilled at 291 tokens/s and decoded one request at 15.3. The weight
stream alone bounds one request at about 21 tokens/s on a P40 (13.8 GiB at 346 GB/s); the DP4A kernels stream the weights at
270 to 310 GB/s for one to four tokens per step, and the remaining 10 ms of a 56 ms step is norms, quantization,
attention and sampling.

**Speculative decoding** (one P40, natural text: eight 300-token wikitext passages, 128 new tokens each, prefill included;
requests run one at a time or four together):

| `num_speculative_tokens` | none | 3 | 5 |
| --- | --- | --- | --- |
| one request, tokens/s | 16.8 | **23.5** | 20.9 |
| four requests, tokens/s | **47.9** | 43.0 | 36.5 |
| accepted tokens per draft step | | 1.22 | 1.34 |

The drafter's first position is accepted about 60% of the time, the second 35%, the third 20%; 7 and 15 draft tokens were
slower in an earlier measurement. Use it for a single stream with `num_speculative_tokens` 3; from about four concurrent
requests plain batching is faster. The draft model runs through the fp32 weight-only kernel (`PascalFmaW4A16LinearKernel`);
with the generic Triton kernel the same run was 40% slower.

## Known limits

* The vision tower runs in fp16 on Pascal; large images are slow (the tower is 1.8 B parameters).
* Prefill is bound by the W4A8 GEMMs (87% of a 2,048-token prefill at 28 TOPS; the existing W8A8 DP4A kernel reaches 28.9),
  and batches of 16 to 32 tokens per step run about twice as slow as the memory bound allows. Both are close to what this
  kernel design gives.
* `PASCAL_ATTN_FLASH_PREFILL` is opt-in. The kernel covers causal and sliding-window attention with 4, 8 or 16 query heads
  per KV head and head size 128; calls with ALiBi, soft-capping, sinks or multimodal prefixes use the general kernel.
  Decode attention still runs through Triton (3 ms of a 56 ms step).
* The int4 cache is vLLM's per-token-head format (Hadamard-rotated, one scale and zero point per token and head), not
  Meta's group-32 format; with the window layers left in fp16 the perplexity matches the fp16 cache.

## Tensor parallelism on two Pascal GPUs

For two local sm_61 GPUs with slow or unreliable peer access, try the optional
host-staged FP16 all-reduce. It applies across model architectures. Enable it
on both ranks and keep vLLM custom all-reduces enabled. Leave
`PASCAL_TP_HOST_REDUCE` unset to use the existing dispatch.

```bash
NCCL_P2P_DISABLE=1 PASCAL_TP_HOST_REDUCE=1 PASCAL_ATTN_FLASH_PREFILL=1 \
  vllm serve /path/Muse-Glimmer-1.5-30B-INT4 --language-model-only -tp 2 \
    --max-model-len 8192 --max-num-seqs 64 --max-num-batched-tokens 512 \
    --kv-cache-dtype int4_per_token_head --kv-cache-dtype-skip-layers sliding_window \
    --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}'
```

Check the TP backend log for `PASCAL_HOST`. Each rank uses a CUDA copy engine
to stage its input in shared host memory, copies the peer's contribution back
and adds in FP32 with one FP16 output rounding. Two device barriers keep
the slots safe across CUDA graph replays. The transport preserves FP16 input
values. It handles nonempty FP16 tensors with a multiple of eight elements
and at most 8 MiB per rank. Other tensors follow the existing fallback path.

Use this option with a single ordered stream of TP collectives on each rank.
Both processes need access to the same Linux `/dev/shm` and permission to pin
16 MiB plus one 4 KiB page. A failure to allocate or register shared memory
stops initialization. A lost peer trips a device trap after roughly 20 seconds
at 1.5 GHz. Restart both workers after a device trap.

On two P40s with PCIe 3.0 x16 and x8, 104 FP16 sums of 64 × 6656 elements
took 43 ms through this backend and about 59 ms with the previous NCCL path.
At 512 rows they took 324 ms and 497 ms respectively. Throughput depends on
the host memory subsystem. Measure single-request latency separately when
optimizing for interactive workloads. To run the GPU regression test, expose
two sm_61 GPUs and run `python -m pytest tests/distributed/test_pascal_host_reduce.py`.

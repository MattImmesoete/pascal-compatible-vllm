# Qwen4-35B-A3B on Pascal GPUs (GGUF)

This page covers serving **Qwen4-35B-A3B** (a 40-layer, 256-expert mixture-of-experts model with linear and sparse
attention) from a quantized GGUF file on NVIDIA **Pascal** cards (compute capability 6.1: Tesla P40, GTX 10-series,
Titan Xp). The validated file is Unsloth's `UD-Q4_K_XL` GGUF (two shards); installation: [Pascal install](pascal_install.md).

Status: **experimental**. Tested on two Tesla P40 (pipeline parallel) and on one Tesla P40. Other cards and other
quantizations were not run.

## Launch

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# two 24 GB cards: every expert stays on the GPUs
vllm serve /path/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
    --tokenizer Qwen/Qwen4-35B-A3B -pp 2 --max-model-len 32768 \
    --reasoning-parser qwen4 --tool-call-parser qwen4 --enable-auto-tool-choice
# one 24 GB card: the same without -pp 2
```

As with any GGUF in vLLM, the model is the first shard and `--tokenizer` is the base model (a Hugging Face repo id or a
local download). Weights and model configuration come from the GGUF; tokenizer, chat protocol and generation defaults
from the base model. No remote code runs: prompts are rendered by Qwen's own Python chat protocol (vendored), so a
control marker typed inside a message stays text. The language-model GGUF has no vision tower; images need the
separate projector file ([Image input](#image-input)).

* `--reasoning-parser qwen4` returns the think block as `reasoning`. Thinking is controlled with `reasoning_effort`:
  the request's `reasoning_effort` takes the OpenAI values (`none`, `minimal`, `medium` and `max` map to Qwen's `off`,
  `low`, `high` and `xhigh`; `low`, `high` and `xhigh` are the same in both), and Qwen's own values can be passed in
  `chat_template_kwargs` (`{"reasoning_effort": "off"}`). Earlier assistant turns keep their thinking when sent back in the `reasoning` field.
* `--tool-call-parser qwen4` with `--enable-auto-tool-choice` returns tool calls with arguments typed by the schema.
* Speculative decoding with the GGUF's built-in MTP head (experimental):
  `--speculative-config '{"method": "mtp", "num_speculative_tokens": 1}'`, optionally with
  `"num_speculative_tokens_per_batch_size": [[1, 4, 1], [5, 32, 0]]` to stop drafting at larger batches. In the
  benchmark it sped up one to eight concurrent requests; 16 and 32 were not measured with MTP. The draft model still
  runs at batches where it does not draft, and each request holds more KV cache.

### Image input

Experimental. Unsloth ships the vision tower as a second GGUF next to the model (`mmproj-F16.gguf`; `BF16` and `F32`
files load too). Name it with `--hf-overrides` (or `PASCAL_GGUF_MMPROJ`):

```bash
vllm serve /path/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --tokenizer Qwen/Qwen4-35B-A3B -pp 2 \
    --hf-overrides '{"pascal_gguf_mmproj": "/path/mmproj-F16.gguf"}' \
    --mm-processor-kwargs '{"size": {"longest_edge": 1048576, "shortest_edge": 65536}}' \
    --limit-mm-per-prompt '{"image": {"count": 8, "width": 1024, "height": 1024}}'
```

* `--limit-mm-per-prompt` counts the images of the whole prompt, so of the whole conversation a client sends back, not
  of one message. A request over the count is rejected with HTTP 400. Set it to the longest image history you need
  (vLLM's default is 999).
* `--mm-processor-kwargs` is what bounds image size: larger images are scaled down to `longest_edge` pixels in total.
  Keep it. Without a cap, a 2048x2048 image ran a 24 GB P40 out of memory at `--gpu-memory-utilization 0.95`.
  The `width` and `height` of `--limit-mm-per-prompt` only size the start-up memory profile.
* The tower runs in FP32 on Pascal cards (FP16 arithmetic is very slow there): a 1024x1024 image took about 3 s on a
  P40 against 14 s in FP16. `PASCAL_GGUF_VISION_DTYPE` overrides it. The tower lives on the first pipeline stage.
* Not tested: video (limited to 0), images together with MTP.

### Engine arguments set by default

Applied only when not given on the command line:

| Argument | Default | Why |
| --- | --- | --- |
| `--no-enable-prefix-caching` | prefix caching off | see [Prefix caching](#prefix-caching) |
| `--max-num-batched-tokens` | 512 with `-pp` > 1; vLLM's own value on one card | chunks of one prompt overlap across pipeline stages |
| compilation | mode `NONE`, CUDA graphs `FULL_DECODE_ONLY` | the decode graph is split at host-driven expert calls |
| `--language-model-only` | on, unless a vision projector is given | the language-model GGUF has no vision tower |
| `NCCL_P2P_DISABLE=1` | multi-GPU with a Pascal card | peer-to-peer copies between P40s return zeros |

### Expert placement

| Variable | Default | Meaning |
| --- | --- | --- |
| `PASCAL_GGUF_CACHE_SLOTS` | `auto` | Expert slots per layer on each card. `auto`: every expert when they all fit (two 24 GB cards), then the whole MoE runs inside the decode CUDA graph; otherwise as many as fit, up to `PASCAL_GGUF_PARTIAL_SLOTS`. A number (or `a,b`, one per card) fixes it. |
| `PASCAL_GGUF_PARTIAL_SLOTS` | `96` | Cap of `auto` when not every expert fits. One 24 GB card: 96 of 256 leaves about 8.5 GiB of KV cache; more slots decode faster and leave less KV cache (128: about 4.4 GiB). |
| `PASCAL_GGUF_PIN_MMAP` | off | `1`: registers the GGUF's expert pages (about 20 GiB, already in the page cache) with the driver so cache misses are copied straight to the card. Faster on one card (one P40: 22.4 -> 26.4 tokens/s at one request); keeps those pages locked in RAM. |

The other variables this architecture sets (`python -m vllm.model_executor.layers.quantization.pascal_gguf.defaults`)
are the validated reference configuration and need no change.

## Correctness

Teacher-forced log-probabilities on three prompts (392, 399 and 2,999 positions) against llama.cpp run with exact
(fp32, reference-order) arithmetic on the same GGUF: mean absolute difference 0.158 / 0.083 / 0.087 with two P40s, and
0.160 / 0.082 / 0.089 with one. llama.cpp's own default arithmetic scores 0.170 on the first prompt against the same
reference. Speculative (MTP) decoding is as close to the reference as plain decoding. All expert kernels of this path are
bit-identical to each other.

## DP4A kernels

Experimental, off by default. All round activations to int8 per 32 values (as llama.cpp does) and multiply with DP4A,
on Pascal (sm_61) only.

* `PASCAL_GGUF_EXPERT_DP4A=1`: the routed experts (Q4_K, Q5_K, Q6_K). With every expert on the GPUs it applies to
  calls of 256 tokens or more (smaller calls use another expert kernel, which has no DP4A path).
* `PASCAL_GGUF_DENSE_DP4A=1`: the quantized (Q8_0) dense layers, from 64 tokens per call. The LM head and the FP16
  linears are not covered.

* `PASCAL_GGUF_DECODE_DP4A=1`: the quantized dense layers and the output head in decode steps of 8 tokens or more
  (about 16 concurrent requests with `-pp 2`, where a step carries about half of them). Short prompt chunks of 8 to 64
  tokens use it too, and results depend on how many requests share a step.

These cut-offs are provisional choices that were not tuned on the engine. With every one of these on and the int8 KV
cache, one of the three accuracy prompts is just outside the llama.cpp-relative bar (0.178 against 0.170).

| Two P40s, prefill of a 32k prompt | tokens/s |
| --- | --- |
| both off | 927 |
| dense | 1,008 |
| experts | 1,395 |
| both | 1,587 |

* The two prefill flags leave decode speed unchanged.
* Accuracy: against llama.cpp with exact arithmetic on three prompts, mean absolute log-probability difference
  0.155 / 0.100 / 0.093 with both (off: 0.158 / 0.083 / 0.088). On 40k- and 130k-token documents the loss rose by at
  most 0.17%, and the same planted facts were recalled.
* Outputs are no longer independent of how tokens are batched: a token computed in a call below a cut-off has exact
  activations. In the prefix-cache check (with the int8 KV cache), cached and uncached requests matched exactly.

## 8-bit KV cache

Experimental, off by default: `--kv-cache-dtype int8_per_token_head` stores keys and values as int8 with one FP32 scale
per token and head. Measured on two P40s:

* **Capacity:** about 1.8x the tokens in the same memory (635,915 to 1,143,947).
* **Speed:** about the same as the FP16 cache: prefill 924 against 927 tokens/s on a 32k prompt; decode 36.1 against
  36.3 tokens/s for one request and 112.5 against 112.9 for four (8k context).
* **Accuracy:** against llama.cpp with exact arithmetic on three prompts, mean absolute log-probability difference
  0.164 / 0.083 / 0.088 (FP16 cache: 0.158 / 0.083 / 0.088). On 40k- and 130k-token documents the loss rose by at most
  0.12% over the FP16 cache, and the same planted facts were recalled. The long documents were source code.
* With prefix caching the block doubles to 2,096 tokens, so only prompts longer than that are reused.
* Not covered: ERNIE (FP16 only), long free-form generations, and the preemption behaviour with prefix caching.

## Prefix caching

Off by default; `--enable-prefix-caching` turns it on (experimental). It reuses whole blocks of 1,056 tokens, from
points where an earlier request saved the recurrent state, so short prompts get no reuse. Checked on two P40s without
speculative decoding, comparing each cached request with the same request computed from scratch:

* Reusing blocks computed by prefill gave bit-identical log-probabilities (up to 129,888 cached tokens; also with an
  image in the prompt, and after cache eviction).
* Reusing blocks written during decoding (the next turn of a conversation) differed by 0.024 in mean absolute
  log-probability over 299 positions, about what the decode and prefill kernels differ by.
* **Known problem:** when the KV cache is too small for the running requests, preemption with prefix caching thrashed
  (420 preemptions for four requests in a deliberately tiny 26k-token cache, against 3 with caching off), and the
  outputs after preemption missed the agreement threshold (87% of positions had the same top token, threshold 90%;
  95% with caching off). Size `--max-model-len` and `--max-num-seqs` so the cache does not run out, or leave prefix
  caching off.

## Performance

Two Tesla P40 (250 W, PCIe 3.0 x16 + x8), `-pp 2`, int8 KV cache and int8 kernels against llama.cpp with a q8_0 KV
cache: 272 total output tokens/s at 64 concurrent requests (llama.cpp 142), about 1,750 prompt tokens/s of prefill,
and 37.3 tokens/s decode speed for one request (llama.cpp 43.4). With the defaults (FP16, FP32): 185 tokens/s at 32
requests, about 945 prompt tokens/s. Full results, setup and method:
[Performance on Pascal GPUs](pascal_performance.md). One-card figures will follow.

## Requirements and limits

* Two 24 GB Pascal cards hold every expert. One card caches part of them and reads the rest from host RAM over PCIe:
  speed then depends on the PCIe link.
* Host RAM: the GGUF (about 24 GiB) is read through the page cache; with `PASCAL_GGUF_PIN_MMAP=1` the expert pages stay
  locked.
* Measured context: a 57k-token prompt with `--max-model-len 65536` (two P40s).
* Prefix caching is opt-in and experimental ([Prefix caching](#prefix-caching)).
* With the transformers versions used here, start-up logs "Error parsing config ... qwen4_moe" while reading the base
  model's own `config.json` (the tokenizer loader tries it); this is harmless.

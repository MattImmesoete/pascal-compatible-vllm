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
# one 24 GB card, text only
vllm serve /path/Muse-Glimmer-1.5-30B-INT4 --language-model-only \
    --max-model-len 32768 --max-num-batched-tokens 512 \
    --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}'
# two 24 GB cards
NCCL_P2P_DISABLE=1 vllm serve /path/Muse-Glimmer-1.5-30B-INT4 -pp 2 \
    --max-model-len 131072 --max-num-batched-tokens 512 \
    --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}'
```

* The checkpoint is bfloat16, which Pascal does not have, so vLLM picks fp16. The model runs in fp16 without overflow on
  everything tested (wikitext-2, pass-key retrieval up to 32k tokens, chat, tool calls and images).
* The first launch compiles the DP4A kernels with `nvcc` (about a minute); the build is cached.
* `NCCL_P2P_DISABLE=1`: peer-to-peer copies between P40s return zeros. Pipeline parallelism does not speed up one request;
  it doubles the KV-cache pool and lifts throughput at 8 or more concurrent requests.
* `--language-model-only` leaves out the vision tower (3.6 GiB in fp16). Without it the tower is loaded and images work:
  pass `--limit-mm-per-prompt '{"image": 4, "video": 0}'` and an `--mm-processor-kwargs` size cap as in
  [Qwen4 on Pascal](pascal_gguf_qwen4.md#image-input).
* `--kv-cache-dtype int8_per_token_head` stores keys and values as int8 with a scale per token and head (see below).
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
| KV cache left, fp16 / int8 | 7.6 GiB: 188,774 / 366,108 tokens as vLLM counts them (global and window layers pooled) |

The global layers cost 13.3 KB per token in fp16 (6.7 KB int8) because of the 2 KV heads; the 39 sliding-window layers hold
at most 2,048 tokens per request. On two cards the weights split evenly (7.7 GiB each) and the pool is 897,841 tokens.

## Accuracy

Perplexity on wikitext-2 (test, raw; 16 chunks of 2,048 tokens), P40, same prompts for every row:

| Configuration | Perplexity | NLL per token |
| --- | --- | --- |
| W4A16 (weight-only, fp32 multiply) | 6.758 | 1.9107 |
| W4A8, the trained recipe (default) | 6.824 | 1.9204 |
| W4A8 with `--kv-cache-dtype int8_per_token_head` | 6.840 | 1.9228 |

The int8 activations cost +0.010 nats per token; the int8 KV cache a further +0.002. The DP4A kernels agree with a float64
evaluation of the same recipe to fp16 rounding (unit tests). Pass-key retrieval (a five-digit key placed at 10%, 50% and 90% depth of a 8k, 16k and 32k-token wikitext prompt) found
the key in 9 of 9 prompts with the fp16 KV cache and in 9 of 9 with the int8 one.

## Speed

Tesla P40s with the board power limit at 150 W (so treat the numbers as relative), CUDA graphs for decode, 128-token
prompts, 64 generated tokens; tokens/s summed over the requests, with the 128-token prefills included in the time:

| Concurrent requests | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| one P40 | 15.3 | 27.3 | 42.8 | 63.2 | 77.2 | 95.6 | |
| one P40, int8 KV cache | 15.3 | 27.3 | 42.5 | 63.1 | 77.2 | 95.3 | |
| two P40 (`-pp 2`) | 15.1 | 27.8 | 41.6 | 66.2 | 111.2 | 139.9 | 175.8 |

Prefill of a 2,048-token prompt: 291 tokens/s on one card (288 with the int8 KV cache), 448 on two. The int8 KV cache costs
no speed at these context lengths. The weight stream alone bounds one request at about 21 tokens/s on a P40 (13.8 GiB at
346 GB/s); the DP4A kernels stream the weights at 270 to 310 GB/s for one to four tokens per step.

**Speculative decoding** (one P40, natural text: eight 300-token wikitext passages, 128 new tokens each, prefill included;
requests run one at a time or four together):

| `num_speculative_tokens` | none | 3 | 5 | 7 | 15 |
| --- | --- | --- | --- | --- | --- |
| one request, tokens/s | 14.9 | **21.7** | 20.1 | 20.2 | 14.2 |
| four requests, tokens/s | **40.8** | 36.5 | 32.7 | 31.8 | 14.2 |
| accepted tokens per draft step | | 1.34 | 1.53 | 1.60 | 1.70 |

The drafter's first position is accepted 64% of the time, the second 36%, the third 20%. Use it for a single stream with
`num_speculative_tokens` 3; from about four concurrent requests plain batching is faster. The draft model runs through the
fp32 weight-only kernel (`PascalFmaW4A16LinearKernel`); with the generic Triton kernel the same run reached 12.8 tokens/s
at `num_speculative_tokens` 7.

## Known limits

* The vision tower runs in fp16 on Pascal; large images are slow (the tower is 1.8 B parameters).
* Prefill reaches 22 TOPS in the GEMMs (the existing W8A8 DP4A kernel reaches 28.9), and batches of 16 to 32 tokens per
  step run about twice as slow as the memory bound allows. Both are untuned.
* Long prompts are slow: attention on a P40 runs through the Triton kernel at about 1 TFLOPS, so prefilling 16k tokens takes
  about two minutes and 32k tokens about five. Decode speed does not depend on it.
* Meta's trained recipe also stores the global layers' KV cache as 4-bit (group 32); this port offers int8 only.

#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Benchmark this fork's `vllm serve` on a GGUF with `vllm bench serve`, and optionally compare it with llama.cpp's
# llama-server on the same GGUF, the same GPUs, the same workloads and the same reservations (sequences, context per
# request, KV pool). Method: benchmarks/pascal/README.md. Results: docs/features/pascal_performance.md.
#
# vLLM only (replace the /path/to placeholders):
#   GGUF=/path/to/Model-00001-of-00002.gguf TOKENIZER=/path/to/base-model-or-hf-repo GPUS=0,1 \
#     benchmarks/pascal/serve_bench.sh
# vLLM and llama.cpp:
#   GGUF=... TOKENIZER=... LLAMA_SERVER=/path/to/llama.cpp/build/bin/llama-server GPUS=0,1 \
#     benchmarks/pascal/serve_bench.sh
#
# PHASES (first argument): hw, vllm, llama, vllm_mtp, llama_mtp. Default: "hw vllm", plus "llama" when LLAMA_SERVER is
# set. Results: one JSON per run plus summary.txt in $OUT.
set -uo pipefail

: "${GGUF:?set GGUF to the first file of the GGUF, e.g. GGUF=/path/to/Model-00001-of-00002.gguf}"
: "${TOKENIZER:?set TOKENIZER to the base model, e.g. TOKENIZER=Qwen/Qwen4-35B-A3B or a local directory}"
: "${LLAMA_SERVER:=}"            # path to llama.cpp's llama-server; empty: vLLM only
: "${VLLM:=vllm}"
: "${GPUS:=0,1}"
: "${PP:=2}"                     # pipeline-parallel size (number of GPUs); 1 for one card
: "${TOKENIZER_MODE:=}"          # e.g. qwen4 for Qwen4 models
: "${SERVED_NAME:=model}"
: "${VLLM_PORT:=8000}"
: "${LLAMA_PORT:=8080}"
: "${THREADS:=8}"                # llama.cpp CPU threads
: "${SLOTS:=32}"                 # concurrent sequences (vLLM --max-num-seqs, llama.cpp -np)
: "${CTX:=16384}"                # tokens per request (vLLM --max-model-len, llama.cpp --kv-unified-per-slot)
: "${OUT:=pascal_bench_$(date -u +%Y%m%dT%H%M%SZ)}"
DEFAULT_PHASES="hw vllm"
[ -n "$LLAMA_SERVER" ] && DEFAULT_PHASES="hw vllm llama"
PHASES=${1:-$DEFAULT_PHASES}
case " $PHASES " in
  *" llama"*) [ -n "$LLAMA_SERVER" ] || { echo "llama phases need LLAMA_SERVER=/path/to/llama-server" >&2; exit 2; }
    MATCH=1 ;;
  *) MATCH=${MATCH:-0} ;;
esac
# KV pool, held equal when llama.cpp runs too (MATCH=1; set MATCH=1 to apply it to vLLM-only runs). vLLM reports its pool
# as "GPU KV cache size: N tokens", computed as num_blocks / (blocks per full-length request) * CTX; choose KV_BLOCKS so
# that N == KV_POOL (the run stops otherwise). Qwen4-35B-A3B: 21 blocks per 16,384-token request (25 with MTP), so
# 210 blocks = 163,840 tokens. Without MATCH, vLLM sizes its pool itself (--gpu-memory-utilization).
: "${KV_POOL:=163840}"
: "${KV_BLOCKS:=210}"
: "${MTP_POOL:=81920}"           # llama.cpp's MTP draft context needs extra memory: smaller pool for the MTP phases
: "${MTP_BLOCKS:=125}"
MTP_JSON='{"method":"mtp","num_speculative_tokens":1,"num_speculative_tokens_per_batch_size":[[1,4,1],[5,32,0]]}'
mkdir -p "$OUT"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
SEED=1000

busy() { [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)" != 0 ]; }

stop() {  # stop a server by its process group (it was started with setsid)
  local g
  g=$(cat "$1" 2>/dev/null) || return 0
  kill -TERM -- "-$g" 2>/dev/null
  for _ in $(seq 90); do kill -0 -- "-$g" 2>/dev/null || break; sleep 2; done
  kill -KILL -- "-$g" 2>/dev/null
  sleep 5
}

wait_ready() {  # pgid-file port
  for _ in $(seq 400); do
    curl -sf "localhost:$2/v1/models" >/dev/null && return 0
    kill -0 -- "-$(cat "$1")" 2>/dev/null || return 1
    sleep 3
  done
  return 1
}

bench() {  # name port args...: one JSON and one summary line per run, a fresh seed each run
  local n=$1 port=$2
  shift 2
  SEED=$((SEED + 1))
  local tm=()
  [ -n "$TOKENIZER_MODE" ] && tm=(--tokenizer-mode "$TOKENIZER_MODE")
  timeout 3600 "$VLLM" bench serve --backend openai --base-url "http://127.0.0.1:$port" --endpoint /v1/completions \
    --model "$SERVED_NAME" --tokenizer "$TOKENIZER" "${tm[@]}" --dataset-name random --random-range-ratio 0 \
    --ignore-eos --temperature 0 --num-warmups 2 --seed "$SEED" --percentile-metrics ttft,tpot,itl,e2el \
    --save-result --result-dir "$OUT" --result-filename "$n.json" "$@" >"$OUT/$n.log" 2>&1
  python3 - "$OUT/$n.json" <<'PY' | tee -a "$OUT/summary.txt"
import json, sys
j = json.load(open(sys.argv[1]))
n = sys.argv[1].split("/")[-1][:-5]
c = max(j["completed"], 1)
inl = j["total_input_tokens"] / c
tpot = j["mean_tpot_ms"]
print(f"{n:28s} ok={j['completed']} in/req={inl:.0f} ttft_mean={j['mean_ttft_ms']:.0f}ms "
      f"prefill_1req_tok/s={inl / (j['mean_ttft_ms'] / 1000):.0f} in_tok/s={j['total_input_tokens'] / j['duration']:.0f} "
      f"tpot_mean={tpot:.1f}ms decode_1req_tok/s={1000 / tpot if tpot else 0:.1f} "
      f"out_tok/s={j['output_throughput']:.1f} total_tok/s={j['total_token_throughput']:.1f}")
PY
}

# Workloads. Prefill: long prompts so prefill dominates the time to first token, 1 output token.
# Decode: 256-token prompts, 256 output tokens (512 for one request). Mixed: prefill and decode together.
sweep() {  # prefix port mode(full|mtp)
  local p=$1 port=$2 mode=$3
  if [ "$mode" = full ]; then
    for L in 2048 4096 8192; do
      bench "${p}_prefill1_$L" "$port" --random-input-len "$L" --random-output-len 1 --max-concurrency 1 --num-prompts 4
    done
    for c in 4 8; do
      bench "${p}_prefillc${c}_4096" "$port" --random-input-len 4096 --random-output-len 1 --max-concurrency "$c" \
        --num-prompts $((3 * c))
    done
  fi
  bench "${p}_decode_c1" "$port" --random-input-len 256 --random-output-len 512 --max-concurrency 1 --num-prompts 4
  local cs="2 4 8 16 32"
  [ "$mode" = mtp ] && cs="2 4 8"  # the MTP pool holds fewer sequences
  for c in $cs; do
    bench "${p}_decode_c$c" "$port" --random-input-len 256 --random-output-len 256 --max-concurrency "$c" \
      --num-prompts $((3 * c))
  done
  bench "${p}_mixed_c1_4096" "$port" --random-input-len 4096 --random-output-len 512 --max-concurrency 1 --num-prompts 3
  [ "$mode" = full ] && bench "${p}_mixed_c16_2048" "$port" --random-input-len 2048 --random-output-len 256 \
    --max-concurrency 16 --num-prompts 48
}

vllm_run() {  # name pool blocks mode extra-args...
  local n=$1 pool=$2 blocks=$3 mode=$4
  shift 4
  busy && { echo "REFUSED $n: GPU busy" | tee -a "$OUT/summary.txt"; return; }
  local pool_args=()
  [ "$MATCH" = 1 ] && pool_args=(--num-gpu-blocks-override "$blocks")
  (CUDA_VISIBLE_DEVICES=$GPUS setsid "$VLLM" serve "$GGUF" --tokenizer "$TOKENIZER" -pp "$PP" --max-model-len "$CTX" \
    --max-num-seqs "$SLOTS" "${pool_args[@]}" --served-model-name "$SERVED_NAME" \
    --host 127.0.0.1 --port "$VLLM_PORT" "$@" >"$OUT/$n.serve.log" 2>&1 &
    echo $! >"$OUT/$n.pgid")
  if wait_ready "$OUT/$n.pgid" "$VLLM_PORT"; then
    local kv
    kv=$(grep -oE 'GPU KV cache size: [0-9,]+ tokens' "$OUT/$n.serve.log" | tail -1 | grep -oE '[0-9,]+' | tr -d ,)
    echo "$n: vLLM KV pool $kv tokens$([ "$MATCH" = 1 ] && echo " (llama.cpp: $pool)")" | tee -a "$OUT/summary.txt"
    if [ "$MATCH" = 1 ] && [ "$kv" != "$pool" ]; then
      echo "STOP $n: pools differ; set the block count so the reported pool equals $pool" | tee -a "$OUT/summary.txt"
      stop "$OUT/$n.pgid"
      exit 5
    fi
    sweep "$n" "$VLLM_PORT" "$mode"
  else
    echo "$n: serve FAILED (see $OUT/$n.serve.log)" | tee -a "$OUT/summary.txt"
  fi
  stop "$OUT/$n.pgid"
}

llama_run() {  # name pool mode extra-args...
  local n=$1 pool=$2 mode=$3
  shift 3
  busy && { echo "REFUSED $n: GPU busy" | tee -a "$OUT/summary.txt"; return; }
  # one unified KV pool shared by SLOTS slots, CTX tokens per slot; no prompt cache (vLLM runs without prefix caching)
  (CUDA_VISIBLE_DEVICES=$GPUS setsid "$LLAMA_SERVER" -m "$GGUF" --alias "$SERVED_NAME" --host 127.0.0.1 \
    --port "$LLAMA_PORT" -ngl 99 -sm layer -fa on -np "$SLOTS" -kvu -c "$pool" --kv-unified-per-slot "$CTX" \
    -t "$THREADS" --no-cache-prompt "$@" >"$OUT/$n.serve.log" 2>&1 &
    echo $! >"$OUT/$n.pgid")
  if wait_ready "$OUT/$n.pgid" "$LLAMA_PORT"; then
    grep -q "retrying without pipeline" "$OUT/$n.serve.log" &&
      echo "WARNING $n: llama.cpp disabled pipeline parallelism (compute buffers too large for the pool)" |
      tee -a "$OUT/summary.txt"
    sweep "$n" "$LLAMA_PORT" "$mode"
  else
    echo "$n: serve FAILED (see $OUT/$n.serve.log)" | tee -a "$OUT/summary.txt"
  fi
  stop "$OUT/$n.pgid"
}

for ph in $PHASES; do
  case $ph in
    hw)
      nvidia-smi --query-gpu=index,name,driver_version,power.limit,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,clocks.max.sm,clocks.max.mem \
        --format=csv | tee "$OUT/hardware.csv"
      [ -n "$LLAMA_SERVER" ] && "$LLAMA_SERVER" --version >"$OUT/llama_version.txt" 2>&1
      "$VLLM" --version >"$OUT/vllm_version.txt" 2>&1
      ;;
    vllm) vllm_run vllm "$KV_POOL" "$KV_BLOCKS" full ;;
    llama) llama_run llama "$KV_POOL" full ;;
    vllm_mtp) vllm_run vllm_mtp "$MTP_POOL" "$MTP_BLOCKS" mtp --speculative-config "$MTP_JSON" ;;
    llama_mtp) llama_run llama_mtp "$MTP_POOL" mtp --spec-type draft-mtp --spec-draft-n-max 1 ;;
    *) echo "unknown phase $ph" >&2; exit 2 ;;
  esac
done
echo "DONE $OUT"

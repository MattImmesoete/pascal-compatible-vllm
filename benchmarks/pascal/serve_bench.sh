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
# set. Results: one JSON per run plus summary.txt in $OUT, and a GPU log (<server run>.gpu.csv) per server run.
# Each workload's random prompts come from a seed derived from the workload name (e.g. decode_c8), so every engine gets
# the same prompts. A watchdog stops the run (exit 6, "ABORT" in summary.txt) if a GPU reaches MAX_TEMP or reports
# thermal slowdown; Ctrl-C or a kill stops the running server too.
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
: "${SEED_BASE:=1000}"           # added to the per-workload seed
: "${DECODE_CS:=2 4 8 16 32}"     # concurrencies of the decode workloads (besides 1); raise SLOTS with them
: "${VLLM_ARGS:=}"               # extra `vllm serve` arguments, e.g. "--kv-cache-dtype int8_per_token_head"
: "${LLAMA_ARGS:=}"              # extra llama-server arguments, e.g. "-ctk q8_0 -ctv q8_0"
: "${MAX_TEMP:=83}"              # abort when any GPU in use reaches this temperature (C)
: "${COOL_TEMP:=50}"             # before each server launch, wait until every GPU in use is at or below this (C) ...
: "${COOL_WAIT:=300}"            # ... or this many seconds have passed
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
SMI_FIELDS=index,timestamp,temperature.gpu,power.draw,clocks.sm,clocks.mem,clocks_event_reasons.hw_thermal_slowdown
SMI_FIELDS+=,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.sw_power_cap,utilization.gpu
mkdir -p "$OUT"
rm -f "$OUT/ABORT"
export CUDA_DEVICE_ORDER=PCI_BUS_ID  # nvidia-smi -i and CUDA_VISIBLE_DEVICES then use the same numbers

RUN=""     # name of the current server run
SERVER=""  # pgid file of the server this script started and has not stopped yet
CLIENT=""  # pid of the running benchmark client
MON=""     # pid of the GPU logger
WD=""      # pid of the watchdog

busy() {  # true if a process uses one of the benchmark GPUs ($GPUS); other GPUs may be busy
  local ids apps
  ids=$(nvidia-smi -i "$GPUS" --query-gpu=uuid --format=csv,noheader 2>/dev/null) || return 0
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null)
  [ -n "$ids" ] || return 0
  [ -n "$apps" ] && grep -qxF -f <(printf '%s\n' "$ids") <<<"$apps"
}

stop() {  # stop a server by its process group (it was started with setsid)
  local g
  g=$(cat "$1" 2>/dev/null) || return 0
  kill -TERM -- "-$g" 2>/dev/null
  for _ in $(seq 90); do kill -0 -- "-$g" 2>/dev/null || break; sleep 2; done
  kill -KILL -- "-$g" 2>/dev/null
  rm -f "$1"
  sleep 5
}

seed_for() {  # workload: a seed that depends only on the workload name, not on the engine or the run order
  echo $((SEED_BASE + $(printf %s "$1" | cksum | cut -d' ' -f1) % 100000))
}

cool_down() {  # name: wait until every GPU in use is at or below COOL_TEMP, at most COOL_WAIT seconds
  local t0=$SECONDS temps hot
  while :; do
    temps=$(nvidia-smi -i "$GPUS" --query-gpu=temperature.gpu --format=csv,noheader,nounits | tr -s ' \n' ' ')
    hot=0
    for t in $temps; do [ "$t" -gt "$COOL_TEMP" ] 2>/dev/null && hot=1; done
    if [ "$hot" = 0 ]; then
      echo "$1: GPU temperatures ${temps% } C after $((SECONDS - t0)) s of cooldown (COOL_TEMP=$COOL_TEMP)" |
        tee -a "$OUT/summary.txt"
      return
    fi
    if [ $((SECONDS - t0)) -ge "$COOL_WAIT" ]; then
      echo "$1: cooldown timed out after $((SECONDS - t0)) s: GPU temperatures ${temps% } C (COOL_TEMP=$COOL_TEMP)" |
        tee -a "$OUT/summary.txt"
      return
    fi
    sleep 5
  done
}

watchdog() {  # name csv: stop the server and this script when a GPU reaches MAX_TEMP or reports thermal slowdown
  local why
  while sleep 2; do
    why=$(awk -F', *' -v max="$MAX_TEMP" '$1 ~ /^[0-9]+$/ && ($3 + 0 >= max || $7 == "Active" || $8 == "Active") {
      print "GPU " $1 " at " $2 ": " $3 " C, hw thermal slowdown " $7 ", sw thermal slowdown " $8; exit }' "$2")
    [ -n "$why" ] || continue
    echo "ABORT $1: $why (MAX_TEMP=$MAX_TEMP)" | tee -a "$OUT/summary.txt" >&2
    echo "$why" >"$OUT/ABORT"
    [ -f "$OUT/$1.pgid" ] && kill -TERM -- "-$(cat "$OUT/$1.pgid")" 2>/dev/null
    kill -TERM $$
    return
  done
}

monitor_start() {  # name: log the GPUs in use once a second to $OUT/<name>.gpu.csv and watch them
  RUN=$1
  nvidia-smi -i "$GPUS" --query-gpu="$SMI_FIELDS" --format=csv -lms 1000 >"$OUT/$1.gpu.csv" 2>&1 &
  MON=$!
  watchdog "$1" "$OUT/$1.gpu.csv" &
  WD=$!
}

monitor_stop() {  # stop the logger and the watchdog; one summary line: max temperature, mean SM clock, throttling
  [ -n "$MON" ] || return 0
  kill "$WD" "$MON" 2>/dev/null
  wait "$WD" "$MON" 2>/dev/null
  WD="" MON=""
  python3 - "$OUT/$RUN.gpu.csv" "$RUN" <<'PY' | tee -a "$OUT/summary.txt"
import csv, sys
from collections import defaultdict

def num(s):
    try:
        return float(s.split()[0])
    except (ValueError, IndexError):
        return None

gpus = defaultdict(list)
with open(sys.argv[1]) as f:
    for r in csv.reader(f, skipinitialspace=True):
        if len(r) >= 10 and r[0].strip().isdigit():
            gpus[r[0].strip()].append(r)
parts = []
for g, rows in sorted(gpus.items()):
    temps = [t for t in (num(r[2]) for r in rows) if t is not None]
    busy = [c for c, u in ((num(r[4]), num(r[9])) for r in rows) if c is not None and (u or 0) > 0]
    reasons = []
    for label, k in (("hw_thermal", 6), ("sw_thermal", 7), ("sw_power_cap", 8)):
        active = sum(r[k].strip() == "Active" for r in rows)
        if active:
            reasons.append(f"{label} {100 * active / len(rows):.0f}%")
    parts.append(
        f"gpu{g} max_temp={max(temps):.0f}C " if temps else f"gpu{g} max_temp=n/a "
    )
    parts[-1] += f"mean_sm_clock_busy={sum(busy) / len(busy):.0f}MHz " if busy else "mean_sm_clock_busy=n/a "
    parts[-1] += "throttle=" + (",".join(reasons) or "none")
n = sum(len(v) for v in gpus.values())
print(f"{sys.argv[2]}: GPU log {n} samples; " + ("; ".join(parts) or "no samples"))
PY
}

cleanup() {  # stop whatever this script started and has not stopped yet
  [ -n "$CLIENT" ] && kill -TERM "$CLIENT" 2>/dev/null
  CLIENT=""
  [ -n "$SERVER" ] && stop "$SERVER"
  SERVER=""
  monitor_stop
}

on_signal() {  # code
  trap - INT TERM
  cleanup
  [ -f "$OUT/ABORT" ] && exit 6
  exit "$1"
}
trap cleanup EXIT
trap 'on_signal 130' INT
trap 'on_signal 143' TERM

wait_ready() {  # pgid-file port
  for _ in $(seq 400); do
    curl -sf "localhost:$2/v1/models" >/dev/null && return 0
    kill -0 -- "-$(cat "$1")" 2>/dev/null || return 1
    sleep 3
  done
  return 1
}

bench() {  # prefix workload port args...: one JSON and one summary line per run, the workload's seed
  local n=${1}_$2 port=$3 seed
  seed=$(seed_for "$2")
  shift 3
  local tm=()
  [ -n "$TOKENIZER_MODE" ] && tm=(--tokenizer-mode "$TOKENIZER_MODE")
  # in the background, so that a signal or the watchdog interrupts the wait at once
  timeout 3600 "$VLLM" bench serve --backend openai --base-url "http://127.0.0.1:$port" --endpoint /v1/completions \
    --model "$SERVED_NAME" --tokenizer "$TOKENIZER" "${tm[@]}" --dataset-name random --random-range-ratio 0 \
    --ignore-eos --temperature 0 --num-warmups 2 --seed "$seed" --percentile-metrics ttft,tpot,itl,e2el \
    --save-result --result-dir "$OUT" --result-filename "$n.json" "$@" >"$OUT/$n.log" 2>&1 &
  CLIENT=$!
  wait "$CLIENT"
  CLIENT=""
  python3 - "$OUT/$n.json" "$seed" <<'PY' | tee -a "$OUT/summary.txt"
import json, sys
j = json.load(open(sys.argv[1]))
n = sys.argv[1].split("/")[-1][:-5]
c = max(j["completed"], 1)
inl = j["total_input_tokens"] / c
tpot = j["mean_tpot_ms"]
print(f"{n:28s} seed={sys.argv[2]} ok={j['completed']} in/req={inl:.0f} ttft_mean={j['mean_ttft_ms']:.0f}ms "
      f"prefill_1req_tok/s={inl / (j['mean_ttft_ms'] / 1000):.0f} in_tok/s={j['total_input_tokens'] / j['duration']:.0f} "
      f"tpot_mean={tpot:.1f}ms decode_per_req_tok/s={1000 / tpot if tpot else 0:.1f} "
      f"total_out_tok/s={j['output_throughput']:.1f} total_tok/s={j['total_token_throughput']:.1f}")
PY
}

# Workloads. Prefill: long prompts so prefill dominates the time to first token, 1 output token.
# Decode: 256-token prompts, 256 output tokens (512 for one request). Mixed: prefill and decode together.
sweep() {  # prefix port mode(full|mtp); WORKLOADS=all|prefill|decode selects a subset
  local p=$1 port=$2 mode=$3 w=${WORKLOADS:-all}
  # warm-up (recorded as warmup_*, not used by the charts): one request at each prompt length, so one-time kernel
  # compilation and autotuning for new shapes do not land in the first measured workload
  for L in 256 2048 4096 8192; do
    bench "$p" "warmup_$L" "$port" --random-input-len "$L" --random-output-len 16 --max-concurrency 1 --num-prompts 1
  done
  if [ "$mode" = full ] && [ "$w" != decode ]; then
    for L in 2048 4096 8192; do
      bench "$p" "prefill1_$L" "$port" --random-input-len "$L" --random-output-len 1 --max-concurrency 1 --num-prompts 4
    done
    for c in 4 8; do
      bench "$p" "prefillc${c}_4096" "$port" --random-input-len 4096 --random-output-len 1 --max-concurrency "$c" \
        --num-prompts $((3 * c))
    done
  fi
  [ "$w" = prefill ] && return
  bench "$p" decode_c1 "$port" --random-input-len 256 --random-output-len 512 --max-concurrency 1 --num-prompts 4
  local cs=$DECODE_CS
  [ "$mode" = mtp ] && cs="2 4 8"  # the MTP pool holds fewer sequences
  for c in $cs; do
    bench "$p" "decode_c$c" "$port" --random-input-len 256 --random-output-len 256 --max-concurrency "$c" \
      --num-prompts $((3 * c))
  done
  bench "$p" mixed_c1_4096 "$port" --random-input-len 4096 --random-output-len 512 --max-concurrency 1 --num-prompts 3
  [ "$mode" = full ] && bench "$p" mixed_c16_2048 "$port" --random-input-len 2048 --random-output-len 256 \
    --max-concurrency 16 --num-prompts 48
}

vllm_run() {  # name pool blocks mode extra-args...
  local n=$1 pool=$2 blocks=$3 mode=$4
  shift 4
  busy && { echo "REFUSED $n: GPU busy" | tee -a "$OUT/summary.txt"; return; }
  local pool_args=()
  [ "$MATCH" = 1 ] && pool_args=(--num-gpu-blocks-override "$blocks")
  cool_down "$n"
  monitor_start "$n"
  SERVER=$OUT/$n.pgid
  (CUDA_VISIBLE_DEVICES=$GPUS setsid "$VLLM" serve "$GGUF" --tokenizer "$TOKENIZER" -pp "$PP" --max-model-len "$CTX" \
    --max-num-seqs "$SLOTS" "${pool_args[@]}" --served-model-name "$SERVED_NAME" \
    --host 127.0.0.1 --port "$VLLM_PORT" $VLLM_ARGS "$@" >"$OUT/$n.serve.log" 2>&1 &
    echo $! >"$OUT/$n.pgid")
  if wait_ready "$OUT/$n.pgid" "$VLLM_PORT"; then
    local kv
    kv=$(grep -oE 'GPU KV cache size: [0-9,]+ tokens' "$OUT/$n.serve.log" | tail -1 | grep -oE '[0-9,]+' | tr -d ,)
    echo "$n: vLLM KV pool $kv tokens$([ "$MATCH" = 1 ] && echo " (llama.cpp: $pool)")" | tee -a "$OUT/summary.txt"
    if [ "$MATCH" = 1 ] && [ "$kv" != "$pool" ]; then
      echo "STOP $n: pools differ; set the block count so the reported pool equals $pool" | tee -a "$OUT/summary.txt"
      stop "$SERVER"
      SERVER=""
      exit 5
    fi
    sweep "$n" "$VLLM_PORT" "$mode"
  else
    echo "$n: serve FAILED (see $OUT/$n.serve.log)" | tee -a "$OUT/summary.txt"
  fi
  stop "$SERVER"
  SERVER=""
  monitor_stop
}

llama_run() {  # name pool mode extra-args...
  local n=$1 pool=$2 mode=$3
  shift 3
  busy && { echo "REFUSED $n: GPU busy" | tee -a "$OUT/summary.txt"; return; }
  cool_down "$n"
  monitor_start "$n"
  SERVER=$OUT/$n.pgid
  # one unified KV pool shared by SLOTS slots, CTX tokens per slot; no prompt cache (vLLM runs without prefix caching)
  (CUDA_VISIBLE_DEVICES=$GPUS setsid "$LLAMA_SERVER" -m "$GGUF" --alias "$SERVED_NAME" --host 127.0.0.1 \
    --port "$LLAMA_PORT" -ngl 99 -sm layer -fa on -np "$SLOTS" -kvu -c "$pool" --kv-unified-per-slot "$CTX" \
    -t "$THREADS" --no-cache-prompt $LLAMA_ARGS "$@" >"$OUT/$n.serve.log" 2>&1 &
    echo $! >"$OUT/$n.pgid")
  if wait_ready "$OUT/$n.pgid" "$LLAMA_PORT"; then
    grep -q "retrying without pipeline" "$OUT/$n.serve.log" &&
      echo "WARNING $n: llama.cpp disabled pipeline parallelism (compute buffers too large for the pool)" |
      tee -a "$OUT/summary.txt"
    sweep "$n" "$LLAMA_PORT" "$mode"
  else
    echo "$n: serve FAILED (see $OUT/$n.serve.log)" | tee -a "$OUT/summary.txt"
  fi
  stop "$SERVER"
  SERVER=""
  monitor_stop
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

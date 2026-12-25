#!/bin/bash
# Copyright 2026 bong-water-water-bong
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# cl-i679 (engine#3482 / #3158): ONE arm of a gate row, for a model too large to serve its arms side by side (Flash-Next
# UD-IQ3_XXS: 58.9 GB resident per arm). Run INSIDE box-hold both, one ticket per arm. Serves the arm, records its
# answers with tools/logprob_agree.py --json (the client runs here against localhost, no model in the client), stops the
# arm. Afterwards, on the dev host: logprob_agree.py --load-route loom=... --load-route fallback=... --load-route cpu=... (#3548).
#
# usage: one-arm.sh ARM OUT_DIR GGUF CARD_DIR RAM_NEED_GB [PRESET]
#   ARM = loom | fallback | cpu. The cpu arbiter runs the SAME shipped 1bit binary with --device cpu, pinned to 8 cores
#   (the box's thermal rule), and is slow at this size: keep its ticket within 45 min with the default 64 tokens.
# A loom-skills package (Flint, ...): set LOOM_SERVE_SH=<skills>/loom-setup/scripts/serve.sh, LOOM_VENV=<loom root>/.venv
# and LOOM_MEM=<memory bytes>; the loom arm then serves CARD_DIR/model.json the way port.sh does (and stops it with the
# sibling stop.sh). Unset: the Flash-Next card's own loom-serve line (hrx-loom 0.3.0, PRESET).
set -u
ARM=$1; O=$2; M=$3; CARD=$4; NEED=$5; PRESET=${6:-bringup}
TOOL=${LOGPROB_AGREE:-${WORK_DIR:-work}/cl-i679/tools/logprob_agree.py}
LS=${WORK_DIR:-work}/cl-i679/hrxloom030/scripts/loom-serve; HSA=/opt/rocm-therock/lib/libhsa-runtime64.so.1
ONEBIT=/opt/1bit-package/1bit/1bit; PORT=18320
mkdir -p "$O"; R=$O/$ARM; mkdir -p "$R"
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
echo "arm $ARM: need ${NEED} GB, available ${avail} GB, floor 16 GB free after" | tee "$R/ram.txt"
if [ $((avail - NEED)) -lt 16 ]; then echo "REFUSED: would leave < 16 GB free" | tee -a "$R/ram.txt"; exit 4; fi
pid=""; cleanup(){ [ -n "${LOOM_SERVE_SH:-}" ] && [ "$ARM" = loom ] && LOOM_SERVE_STATE=$R/state bash "$(dirname "$LOOM_SERVE_SH")/stop.sh" onearm > /dev/null 2>&1
  [ -n "$pid" ] && { kill "$pid" 2>/dev/null; sleep 3; kill -9 "$pid" 2>/dev/null; }
  awk '/MemAvailable/{print "memavail_end_gb", int($2/1048576)}' /proc/meminfo >> "$R/ram.txt"; chown -R bcloud:bcloud "$O" 2>/dev/null; }
trap cleanup EXIT
{ "$ONEBIT" --version 2>&1 | head -1; sha256sum "$TOOL"; uname -r; date -u +%FT%TZ; } > "$R/provenance.txt"
case $ARM in
  fallback) "$ONEBIT" serve -m "$M" --device hrx --no-loom --no-mtp --port $PORT > "$R/serve.log" 2>&1 & pid=$!; body=full ;;
  cpu)      taskset -c 0-7 "$ONEBIT" serve -m "$M" --device cpu --no-mtp --port $PORT > "$R/serve.log" 2>&1 & pid=$!; body=full ;;
  loom)     body=minimal
            if [ -n "${LOOM_SERVE_SH:-}" ]; then
              export LOOM_SERVE_STATE=$R/state
              VENV=${LOOM_VENV:?LOOM_VENV} bash "$LOOM_SERVE_SH" onearm $PORT amdgpu "${LOOM_MEM:?LOOM_MEM}" "$CARD/model.json" \
                > "$R/serve.log" 2>&1 || { echo "arm loom: serve.sh failed (see serve.log)" | tee "$R/failed"; tail -20 "$R/serve.log"; exit 3; }
              pid=$(cat "$R/state/onearm.pid" 2>/dev/null)
            else
              IREE_HAL_AMDGPU_LIBHSA_PATH=$HSA "$LS" --model="$CARD/model.json" --preset="$PRESET" --device=amdgpu:// \
                --listen=127.0.0.1:$PORT --heartbeat_ms=0 > "$R/serve.log" 2>&1 & pid=$!
            fi ;;
  *) echo "arm: loom, fallback or cpu" >&2; exit 2 ;;
esac
ready=0; for i in $(seq 1 450); do
  kill -0 $pid 2>/dev/null || break
  [ "$(curl -s -o /dev/null -w '%{http_code}' localhost:$PORT/v1/models)" = 200 ] && { ready=1; break; }; sleep 2; done
[ $ready = 1 ] || { echo "arm $ARM not ready (see serve.log)" | tee "$R/failed"; tail -20 "$R/serve.log"; exit 3; }
echo "ready after ~$((i * 2)) s" >> "$R/ram.txt"
python3 -I "$TOOL" --route "$ARM=http://127.0.0.1:$PORT:$body" --thinking off --json "$R/report.json" > "$R/agree.txt" 2>&1
rc=$?; echo "logprob_agree rc=$rc" | tee -a "$R/ram.txt"
# PERF=1: the #3158 speed row on the same arm, loom-benchmark perf.py --long (short/2k/32k decode, 1k-32k prefill + TTFT;
# loom = client-side streaming, fallback = llama-server's own timings, as perf.py documents). PERF_PY = a python with its
# deps (the flint Loom root's .tools), PERF_DIR = loom-benchmark/scripts. Alternate the arm order across tickets.
if [ "${PERF:-0}" = 1 ] && [ "$ARM" != cpu ]; then
  kind=llama; [ "$ARM" = loom ] && kind=loom
  ( cd "$R" && "${PERF_PY:?PERF_PY}" "${PERF_DIR:?PERF_DIR}/perf.py" http://127.0.0.1:$PORT "$ARM" --kind $kind --long --no-campaign \
      --log "$R/perf_log.jsonl" > "$R/perf.txt" 2>&1 ); echo "perf rc=$? $(tail -1 "$R/perf.txt" | cut -c1-200)" | tee -a "$R/ram.txt"
fi
# SEQ_PROBE=1: the flint overflow / stale-slot sequence on the same running arm (tools/seq_probe.py beside this script)
if [ "${SEQ_PROBE:-0}" = 1 ]; then
  python3 -I "$(dirname "$0")/seq_probe.py" http://127.0.0.1:$PORT "$R/seq.json" > "$R/seq.txt" 2>&1
  echo "seq_probe rc=$? $(tail -1 "$R/seq.txt")" | tee -a "$R/ram.txt"
fi
grep -c "page fault" /var/log/messages 2>/dev/null | sed 's/^/page_fault_lines_total /' >> "$R/ram.txt"
exit $rc

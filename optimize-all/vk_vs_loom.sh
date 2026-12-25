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
# cl-i679, LOOM-OPTIMIZE-ALL (owner 11-28: "loom is supposed to beat vulkan every time"): one model's Vulkan-vs-Loom
# baseline, run INSIDE box-hold both (one ticket per model, < 90 min). Same GGUF bytes both sides, same box, same prompts.
#   Vulkan arm = Lemonade's llamacpp:vulkan (b11846) on the image-matched Mesa RADV, exactly cl-release's #3584 harness
#                (VK_DRIVER_FILES=${WORK_DIR:-work}/cl-release/radv/radeon_icd.json, LD_LIBRARY_PATH=the backend dir, -ngl 99 -fa 1).
#   Loom arm   = the shipped /opt/1bit-package/loom/loom-serve 0.3.0 on the route card with the route's flags
#                (--preset=chat --pool_backing=fixed --device=amdgpu://), as cl-220's prof.py serves it.
# Rows: llama-bench pp512 / pp8192 / tg128 at depth 0 and 8192 (Vulkan), then loom-benchmark perf.py --long (decode short
# + after 2k / 32k, prefill 1k-32k, TTFT) and c4_steady.py (4 streams) for both arms, interleaved V L V L.
# usage: vk_vs_loom.sh TAG CARD_DIR GGUF SHA256 RAM_NEED_GB
set -u
TAG=$1; CARD=$2; M=$3; SHA=$4; NEED=$5
O=${WORK_DIR:-work}/cl-i679/optimize/$TAG-$(date -u +%Y%m%dT%H%M%SZ); mkdir -p "$O"; R=$O/run.txt
VB=${LLAMACPP_VULKAN_DIR:?set LLAMACPP_VULKAN_DIR}; ICD=${WORK_DIR:-work}/cl-release/radv/radeon_icd.json
LS=/opt/1bit-package/loom/loom-serve
PY=${WORK_DIR:-work}/cl-i679/flint/tools/loom/.tools/bin/python; PERF=${WORK_DIR:-work}/cl-i679/flint/tools/skills/loom-benchmark/scripts
VP=18330; LP=18331
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
{ echo "start $(date -Is) $TAG avail ${avail} GB kernel $(uname -r) load1 $(cut -d' ' -f1 /proc/loadavg)"
  echo "gguf $M"; echo "card $CARD"; "$LS" --version 2>&1 | head -1; ls -la "$VB/llama-server" | awk '{print "vulkan llama-server", $5, $6, $7, $8}'; } | tee "$R"
[ $((avail - NEED)) -ge 16 ] || { echo "REFUSED: ${avail} GB available, need $NEED + 16" | tee -a "$R"; exit 4; }
got=$(sha256sum "$M" | cut -d' ' -f1); [ "$got" = "$SHA" ] || { echo "REFUSED: sha256 $got != pinned $SHA" | tee -a "$R"; exit 4; }
echo "sha256 ok $SHA" | tee -a "$R"
MID=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]+'/model.json'))['model']['id'])" "$CARD")
pid=; stop(){ [ -n "$pid" ] && { kill "$pid" 2>/dev/null; sleep 4; kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; }; pid=; }
trap 'stop; chown -R bcloud:bcloud "$O" 2>/dev/null' EXIT
ready(){ for i in $(seq 1 300); do kill -0 "$pid" 2>/dev/null || return 1; [ "$(curl -s -o /dev/null -w '%{http_code}' localhost:$1/v1/models)" = 200 ] && return 0; sleep 2; done; return 1; }
vk_serve(){ VK_DRIVER_FILES=$ICD LD_LIBRARY_PATH=$VB "$VB/llama-server" -m "$M" -ngl 99 -fa on -c 40960 -np "$1" --port $VP \
              > "$O/vk-serve-np$1.log" 2>&1 & pid=$!; ready $VP; }
loom_serve(){ "$LS" --model="$CARD/model.json" --device=amdgpu:// --listen=127.0.0.1:$LP --heartbeat_ms=0 --preset=chat \
              --pool_backing=fixed > "$O/loom-serve.log" 2>&1 & pid=$!; ready $LP; }
# 1. llama-bench, Vulkan (cl-release's flags, extended to the brief's long-context rows)
VK_DRIVER_FILES=$ICD LD_LIBRARY_PATH=$VB timeout 1500 "$VB/llama-bench" -m "$M" -ngl 99 -fa 1 -p 512,8192 -n 128 -d 0,8192 -r 3 -o md \
  > "$O/vk-llama-bench.md" 2> "$O/vk-llama-bench.err"; echo "vulkan llama-bench rc=$?" | tee -a "$R"
grep -E "Vulkan|RADV" "$O/vk-llama-bench.err" | head -2 | tee -a "$R"
# 2. perf.py --long + c4, interleaved V L V L (c4 in round 1)
for round in 1 2; do
  if vk_serve 1; then (cd "$O" && timeout 1500 "$PY" "$PERF/perf.py" http://127.0.0.1:$VP "vulkan-r$round" --kind llama --long --no-campaign \
       --log "$O/perf_log.jsonl" > "$O/vk-perf-r$round.txt" 2>&1); echo "vulkan perf r$round rc=$?" | tee -a "$R"
  else echo "vulkan llama-server not ready (vk-serve-np1.log)" | tee -a "$R"; fi; stop
  if [ $round = 1 ] && vk_serve 4; then (cd "$O" && timeout 900 "$PY" "$PERF/c4_steady.py" http://127.0.0.1:$VP 4 --log "$O/perf_log.jsonl" \
       > "$O/vk-c4.txt" 2>&1); echo "vulkan c4 rc=$?" | tee -a "$R"; fi; stop
  if loom_serve; then (cd "$O" && timeout 1500 "$PY" "$PERF/perf.py" http://127.0.0.1:$LP "loom-r$round" --kind loom --model "$MID" --long \
       --no-campaign --log "$O/perf_log.jsonl" > "$O/loom-perf-r$round.txt" 2>&1); echo "loom perf r$round rc=$?" | tee -a "$R"
    [ $round = 1 ] && { (cd "$O" && timeout 900 "$PY" "$PERF/c4_steady.py" http://127.0.0.1:$LP 4 --model "$MID" --log "$O/perf_log.jsonl" \
       > "$O/loom-c4.txt" 2>&1); echo "loom c4 rc=$?" | tee -a "$R"; }
  else echo "loom-serve not ready (loom-serve.log)" | tee -a "$R"; fi; stop
done
echo "done $(date -Is)" | tee -a "$R"

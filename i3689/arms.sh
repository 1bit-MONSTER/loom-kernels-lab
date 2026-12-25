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
# engine#3689 confirming run (cl-i679): the release check's hrx-placement measurement, three arms, inside `box-hold gpu`.
#   A: the row's own command (default)                  -> expect the Loom route line + ~40.5 GB (the FAIL)
#   B: + --no-loom (HRX llama-server, the mapped path)  -> expect ~3.2 GB
#   C: + --no-loom + GGML_HRX_MODEL_BUFFER_COPY=1       -> expect ~4.5 GB
# Same serve flags as hrxp_arm (--device hrx --ctx-size 512), same short question, the same fdinfo drm-total-gtt sum over
# the arm's whole process tree (release-check.sh hrxp_gtt/hrxp_tree, simplified), then the arm is stopped.
set -u
O=${WORK_DIR:-work}/cl-i679/i3689/run-$(date -u +%Y%m%dT%H%M%SZ); mkdir -p "$O"; R=$O/run.txt
B=${ONEBIT:-/usr/local/bin/1bit}
M=${MODEL:-${LEMONADE_HF_HUB:?set MODEL or LEMONADE_HF_HUB}/models--unsloth--Qwen3-4B-Instruct-2507-GGUF/snapshots/a06e946bb6b655725eafa393f4a9745d460374c9/Qwen3-4B-Instruct-2507-Q4_K_M.gguf}
{ echo "start $(date -Is) kernel $(uname -r)"; "$B" --version 2>&1 | head -1; ls -l "$M" | awk '{print "model", $5, "B"}'; } | tee "$R"
tree() { local p=$1 c; echo "$p"; for c in $(ps -eo pid=,ppid= | awk -v p="$p" '$2==p {print $1}'); do tree "$c"; done; }
gtt() { local k=0 p fd v n u; for p in "$@"; do for fd in /proc/$p/fdinfo/*; do
  v=$(sed -n 's/^drm-total-gtt:[[:space:]]*\([0-9]*\)[[:space:]]*\([A-Za-z]*\).*/\1 \2/p' "$fd" 2>/dev/null | head -1); [ -n "$v" ] || continue
  n=${v%% *}; u=${v#* }; case "$u" in KiB) k=$((k+n));; MiB) k=$((k+n*1024));; GiB) k=$((k+n*1048576));; *) k=$((k+n/1024));; esac
  done; done; echo $((k/1024)); }
Q='{"messages":[{"role":"user","content":"Hello there, how are you?"}],"max_tokens":64,"temperature":0}'
arm() {  # <name> <port> <extra serve args> <copy 0|1>
  local name=$1 port=$2 extra=$3 copy=$4 pg i
  if [ "$copy" = 1 ]; then export GGML_HRX_MODEL_BUFFER_COPY=1; else unset GGML_HRX_MODEL_BUFFER_COPY; fi
  setsid "$B" serve -m "$M" --device hrx --ctx-size 512 $extra --host 127.0.0.1 --port "$port" > "$O/serve-$name.log" 2>&1 & pg=$!
  for i in $(seq 1 90); do kill -0 $pg 2>/dev/null || break
    curl -sf -m 120 -H 'Content-Type: application/json' -d "$Q" "http://127.0.0.1:$port/v1/chat/completions" > "$O/answer-$name.json" 2>/dev/null && break; sleep 2; done
  local g; g=$(gtt $(tree $pg))
  echo "arm $name ($extra copy=$copy): own GTT ${g} MiB; answered=$(grep -c '"choices"' "$O/answer-$name.json" 2>/dev/null); route: $(grep -a -m1 -o 'loom route [^:]*: .*-> loom-serve card [^ ]*\|not applied:.*' "$O/serve-$name.log" | head -1 | cut -c1-150)" | tee -a "$R"
  kill -TERM -- -$pg 2>/dev/null; sleep 3; kill -KILL -- -$pg 2>/dev/null
  for p in $(tree $pg 2>/dev/null); do kill -KILL $p 2>/dev/null; done; sleep 3
}
arm A 18350 "" 0
arm B 18351 "--no-loom" 0
arm C 18352 "--no-loom" 1
echo "leftover serve processes: $(ps -eo args | grep -c "[1]bit serve -m $M")" | tee -a "$R"
chown -R bcloud:bcloud "$O" 2>/dev/null
echo "done $(date -Is)" | tee -a "$R"

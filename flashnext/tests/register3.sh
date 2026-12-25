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
# cl-i679 (engine#679): register the spliced Flash-Next card (UD-IQ3_XXS) under loom-serve 0.3.0 and ask one known-answer
# question. Run INSIDE box-hold (both locks), <= 45 min. RAM need ~72 GB (58.9 GB resident weights, PLE gathered on demand,
# KV + scratch for the 1 x 32k bringup preset); refuses to start if that would leave < 16 GB free.
set -u
D=${WORK_DIR:-work}/cl-i679; CARD=$D/flashnext-card; O=$D/runs/fn-register-$(date -u +%Y%m%dT%H%M%SZ); mkdir -p $O
LS=$D/hrxloom030/scripts/loom-serve; HSA=/opt/rocm-therock/lib/libhsa-runtime64.so.1; PORT=18311
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); load=$(cut -d' ' -f1 /proc/loadavg)
echo "start $(date -Is) avail ${avail} GB load1 ${load}" | tee $O/run.txt
[ $((avail - 72)) -ge 16 ] || { echo "REFUSED: ${avail} GB available, need 72 + 16" | tee -a $O/run.txt; chown -R bcloud:bcloud $O; exit 4; }
{ sha256sum $LS; uname -r; ls -l $CARD/parameter/; } > $O/provenance.txt 2>&1
pid=; cleanup(){ [ -n "$pid" ] && { kill $pid 2>/dev/null; sleep 5; kill -9 $pid 2>/dev/null; }; awk '/MemAvailable/{print "memavail_end_gb", int($2/1048576)}' /proc/meminfo >> $O/run.txt; chown -R bcloud:bcloud $O; }
trap cleanup EXIT
ulimit -l unlimited
IREE_HAL_AMDGPU_LIBHSA_PATH=$HSA $LS --model=$CARD/model.json --preset=bringup --device=amdgpu:// \
  --listen=127.0.0.1:$PORT --heartbeat_ms=0 > $O/serve.log 2>&1 & pid=$!
t0=$(date +%s); ready=0
for i in $(seq 1 900); do
  kill -0 $pid 2>/dev/null || { echo "serve EXITED after $(( $(date +%s) - t0 )) s" | tee -a $O/run.txt; tail -40 $O/serve.log > $O/serve.tail; exit 3; }
  curl -s localhost:$PORT/v1/status | grep -q '"ready"' && { ready=1; break; }; sleep 2; done
echo "ready=$ready after $(( $(date +%s) - t0 )) s; memavail $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GB" | tee -a $O/run.txt
[ $ready = 1 ] || { tail -40 $O/serve.log > $O/serve.tail; exit 5; }
curl -s -m 300 localhost:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"unsloth-Qwen3.8-Flash-Next-loom","messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"max_tokens":16,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}' > $O/answer.json
echo "answer: $(head -c 600 $O/answer.json)" | tee -a $O/run.txt
grep -q '391' $O/answer.json && echo "KNOWN_ANSWER PASS" | tee -a $O/run.txt || echo "KNOWN_ANSWER FAIL" | tee -a $O/run.txt

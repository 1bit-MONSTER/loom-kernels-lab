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
# cl-loom: a PRELIMINARY gate row on the dev host (loom-serve on the RX 9070 XT gfx1201 vs llama.cpp CPU arbiter), for when
# "$BOX_HOST" is unavailable. Not the gate (the gate is gfx1151 + our shipped fallback). usage: agree-devhost.sh TAG GGUF CARD MEM
set -u
TAG=$1; M=$2; CARD=$3; MEM=$4; O=${LOCAL_WORK:-work}/cl-loom/out/$TAG-$(date +%H%M); mkdir -p $O
LS=${LOOM_SERVE:-loom-serve}; LL=${LLAMA_SERVER_CPU:-llama-server}
# loom-serve pins buffers through io_uring: the default 8 MiB memlock gives "buffer pin preparation RESOURCE_EXHAUSTED".
# Raise it for this script's own process only (children inherit), instead of running loom-serve as root.
sudo -n prlimit --pid $$ --memlock=unlimited:unlimited && echo "memlock $(ulimit -l)" > /dev/null
pids=(); cleanup(){ for p in "${pids[@]}"; do kill $p 2>/dev/null; done; sleep 2; for p in "${pids[@]}"; do kill -9 $p 2>/dev/null; done; }
trap cleanup EXIT
{ sha256sum $(readlink -f $M) $LS; $LL --version 2>&1 | head -1; uname -r; } > $O/provenance.txt
taskset -c 0-7 $LL -m $M --jinja --port 18312 -c 4096 -t 8 > $O/cpu.serve.log 2>&1 & pids+=($!)
IREE_HAL_AMDGPU_LIBHSA_PATH=${HSA_LIB:?set HSA_LIB to libhsa-runtime64.so} $LS --model=$CARD/model.json --preset=chat \
  --device=amdgpu:// --listen=127.0.0.1:18311 --heartbeat_ms=0 --memory_bytes=$MEM > $O/loom.serve.log 2>&1 & pids+=($!)
ready=0; for i in $(seq 1 150); do
  c=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:18312/v1/models); b=$(curl -s http://127.0.0.1:18311/v1/status | grep -c '"ready"')
  [ "$c" = 200 ] && [ "$b" -ge 1 ] && { ready=1; break; }; sleep 2; done
echo "ready=$ready after ${i}x2s" | tee $O/ready.txt
[ $ready = 1 ] || { echo "not ready"; tail -5 $O/*.serve.log; exit 3; }
python3 -u ${LOGPROB_AGREE:-tools/logprob_agree.py} --route loom=http://127.0.0.1:18311:minimal --route cpu=http://127.0.0.1:18312:full \
  --thinking off --text-only --match-by text --max-tokens 64 --repeat 2 --json $O/agree.json > $O/agree.log 2>&1; echo "agree rc=$?" >> $O/agree.log
tail -30 $O/agree.log; echo OUT=$O

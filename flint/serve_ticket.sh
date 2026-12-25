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
# Flint ticket B (run INSIDE box-hold both, RAM_NEED 71G = the package's memory_bytes): port.sh FROM=build stages 3-6
# on our pinned bytes with the patched kit (gen_moe.py: the low-bit expert formats): build, serve, kernel unit tests,
# smoke test (chat, thinking off, a tool call). port.sh leaves loom-serve running; this ticket always stops it.
set -u
T=${WORK_DIR:-work}/cl-i679/flint/tools; W=${WORK_DIR:-work}/cl-i679/flint/port; R=$W/serve-run.txt
export HF_HOME=${WORK_DIR:-work}/cl-i679/flint/hf LOOM_ROOT=$T/loom FROM=build KIT=$W/kit LOOM_SERVE_STATE=$W/state
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
echo "start $(date -Is) avail ${avail} GB load1 $(cut -d' ' -f1 /proc/loadavg)" | tee $R
[ $((avail - 71)) -ge 16 ] || { echo "REFUSED: ${avail} GB available, need 71 + 16" | tee -a $R; exit 4; }
before=$(grep -c "page fault" /var/log/messages 2>/dev/null)
stop(){ LOOM_SERVE_STATE=$W/state bash $T/skills/loom-setup/scripts/stop.sh port > /dev/null 2>&1; }
trap 'stop; chown -R bcloud:bcloud $W 2>/dev/null' EXIT
ulimit -l unlimited
t0=$(date +%s)
timeout 2400 bash $T/skills/loom-port-llm/port.sh unsloth/flint-GGUF:flint-UD-Q4_K_XL.gguf $W 8160 auto RecursiveSI/flint > $W/serve.log 2>&1
rc=$?
after=$(grep -c "page fault" /var/log/messages 2>/dev/null)
echo "port.sh rc=$rc in $(( $(date +%s) - t0 )) s, page faults $((after - before))" | tee -a $R
grep -a -E "^== |PORT_RESULT|STOP|kernel tests|passed|FAIL" $W/serve.log | tail -12 | cut -c1-240 | tee -a $R
[ -f $W/ktest.log ] && tail -3 $W/ktest.log | tee -a $R
echo "done $(date -Is)" | tee -a $R

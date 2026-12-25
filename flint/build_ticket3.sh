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
# Flint ticket A3: as A2, plus the gen_moe.py fix that renames %wraw per unrolled slot (bf16 router weights; A2 build parsed-failed at serve: duplicate %wraw).
# Flint ticket A2 (resume FROM=build with the kit copy whose gen_moe.py knows the low-bit expert formats IQ4_NL/IQ4_XS/Q3_K/IQ3_S).
# Flint 40B-A2.5B on Loom (owner 11-27, the brief FLINT-LOOM.md), ticket A: loom-port-llm port.sh stages 1-3
# (STOP_AFTER=build: no serve, NO GPU) on OUR pinned bytes, unsloth/flint-GGUF @20468edf flint-UD-Q4_K_XL.gguf
# (sha 63c2ecc4), reference loom-fun/ggml-org-Flint-loom, loom-skills 618f89e, hrx-loom 0.2.0 (the card's SDK).
# CPU job: run under thermal-run.sh in its own session; capped so the box keeps >= 16 GB free.
set -u
T=${WORK_DIR:-work}/cl-i679/flint/tools; W=${WORK_DIR:-work}/cl-i679/flint/port; mkdir -p $W
export HF_HOME=${WORK_DIR:-work}/cl-i679/flint/hf LOOM_ROOT=$T/loom STOP_AFTER=build FROM=build KIT=$W/kit
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
echo "start $(date -Is) avail ${avail} GB skills $(cat $T/skills/LOOM_SKILLS_REV)" | tee $W/build3-run.txt
cap=$((avail - 16)); [ $cap -ge 24 ] || { echo "REFUSED: ${avail} GB available" | tee -a $W/build3-run.txt; exit 4; }
t0=$(date +%s)
/usr/bin/time -v -o $W/build3-time.txt timeout 2700 prlimit --as=$((cap * 1024 * 1024 * 1024)) \
  bash $T/skills/loom-port-llm/port.sh unsloth/flint-GGUF:flint-UD-Q4_K_XL.gguf $W 8160 auto RecursiveSI/flint > $W/build3.log 2>&1
rc=$?
echo "port.sh rc=$rc in $(( $(date +%s) - t0 )) s, peak RSS $(awk -F': ' '/Maximum resident/{print int($2/1048576) " GB"}' $W/build3-time.txt)" | tee -a $W/build3-run.txt
grep -E "PORT_RESULT|STOP" $W/build3.log | tail -3 | tee -a $W/build3-run.txt

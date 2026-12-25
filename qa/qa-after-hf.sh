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
# reads the HF token from stdin first (never a command line or a file), then waits until cl-hf's #3660 release ticket has
# held the box and finished (max 60 min), then starts qa-gated.sh (orchestrator all-clear 23:46Z: cl-hf goes first)
read -r HF_TOKEN; export HF_TOKEN; cd ${WORK_DIR:-work}/cl-i679/qa || exit 1
(
# v2 (11-30 00:2xZ): v1 started 49 s BEFORE cl-hf's ticket took the GPU - the ticket moved from the queue to the holder
# file, and one poll in between saw neither. Now cl-hf's ticket must be ABSENT on 3 consecutive polls (90 s) after it
# was seen, and the window is 3 h (its ticket's timeout is 1 h; the orchestrator said ~20-30 min).
seen=0 gone=0
for i in $(seq 1 360); do
  w="$(cat /tmp/box-locks/box-gpu.who /tmp/box-locks/box-npu.who 2>/dev/null) $(head -qn1 /tmp/box-locks/queue/* 2>/dev/null)"
  if printf '%s' "$w" | grep -q 'cl-hf.*3660'; then seen=1 gone=0
  elif [ $seen = 1 ]; then gone=$((gone + 1)); [ $gone -ge 3 ] && break; fi
  sleep 30
done
echo "$(date +%T) starting after cl-hf #3660 (seen=$seen)" >> qa.log
CONV=${WORK_DIR:-work}/cl-i679/qa/conv setsid nohup bash qa-gated.sh > qa-gated.out 2>&1 < /dev/null &
) > /dev/null 2>&1 < /dev/null &
echo "waiter started"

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
# Copyright 2026 1bit-MONSTER. Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file
# except in compliance with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# cl-loomfun LB27 coverage pass: stock loom-skills kit (kit-stock) builds a TEXT-ONLY card (VISION=0 SPEC=off) for every
# unsloth/Qwen3.8-27B-GGUF file from its SPARSE header-only copy. CPU only, nice 19, no box. Result: builds/<file>/result.
set -u; D=${WORK_DIR:-work}/cl-loomfun/lb27; K=$D/kit-stock; T=${WORK_DIR:-work}/cl-loom/loomroot/.tools/bin/python
TOK=${WORK_DIR:-work}/cl-loomfun/opt27b/port-f7base/tok/tokenizer.json
mkdir -p $D/builds; : > $D/builds/summary.txt
while read -r f; do q=${f#Qwen3.8-27B-}; q=${q%.gguf}; W=$D/builds/$q; rm -rf $W; mkdir -p $W/gguf $W/tok
  ln -s $D/sp/unsloth/$f $W/gguf/$f; cp $TOK $W/tok/
  ( cd $W && nice -n 19 $T $K/skills/loom-port-llm/starter/inspect_gguf.py $W/gguf/$f cfg.json > inspect.log 2>&1 ) || { echo "$q INSPECT-FAIL $(tail -1 $W/inspect.log)" >> $D/builds/summary.txt; continue; }
  slug=unsloth-Qwen3.8-27B-$q
  ( cd $D && LOOM_ROOT=${WORK_DIR:-work}/cl-loom/loomroot VISION=0 SPEC=off SLUG=$slug FROM=build STOP_AFTER=build nice -n 19 \
      timeout 1200 $K/skills/loom-port-llm/port.sh unsloth/Qwen3.8-27B-GGUF:$f $W 8160 auto qwen3.8-27b-$(echo $q | tr A-Z a-z) > $W/port.log 2>&1 ); rc=$?
  nk=$(grep -c "\.loom" <(ls $W/pkg/program 2>/dev/null)); err=$(tr '\r' '\n' < $W/port.log | strings | grep -i -E "error|unsupported|not supported|no kernel|STOP" | head -2 | tr '\n' ' ' | cut -c1-300)
  echo "$q rc=$rc programs=$nk ${err}" >> $D/builds/summary.txt
done < $D/us.files
cat $D/builds/summary.txt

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
# cl-loomfun LB27: B arm of the first A/B - every built baseline card rebuilt with kit-family (loom-skills origin/main + a
# local model node carrying the routed UD-Q4_K_XL card's settled choices to the same-geometry files). Same cfg/tok/bytes.
# CPU only, nice 19. -> lb27/cards-kb/<name>/pkg, summary-kb.txt (kernel count, resolved choices count, build log head)
set -u; D=${WORK_DIR:-work}/cl-loomfun/lb27; K=$D/kit-family; T=${WORK_DIR:-work}/cl-loom/loomroot/.tools/bin/python
mkdir -p $D/cards-kb; : > $D/cards-kb/summary-kb.txt
for A in $D/cards/* $D/ld/ggml-org-Qwen3.8-27B-loom; do n=$(basename $A); [ -d $A/pkg/program ] || continue
  case $n in UD-Q4_K_XL|bartowski-Qwen3.8-27B-loom) continue;; esac          # already on their own kb node
  W=$D/cards-kb/$n; rm -rf $W; mkdir -p $W; cp -a $A/gguf $A/tok $A/cfg.json $A/EXPECTED $W/
  repo=$(cut -d' ' -f3 $W/EXPECTED | head -1 | cut -d@ -f1); first=$(ls $W/gguf/*.gguf | head -1)
  mid=$($T -c "import json;print(json.load(open('$A/pkg/model.json'))['model']['id'])")
  ( cd $D && LOOM_ROOT=${WORK_DIR:-work}/cl-loom/loomroot VISION=0 HF_HUB_OFFLINE=1 FROM=build STOP_AFTER=build nice -n 19 \
      timeout 1200 $K/skills/loom-port-llm/port.sh $repo:$(basename $first) $W 8160 auto $mid > $W/port.log 2>&1 ); rc=$?
  if [ $rc = 0 ]; then for l in $W/pkg/parameter/*.gguf; do b=$(basename $l); t=$(readlink $A/pkg/parameter/$b); rm -f $l; ln -s $t $l; done; fi
  nr=$($T -c "import json;print(len(json.load(open('$W/pkg/llm_config.json'))['resolved']['choices']))" 2>/dev/null)
  nb=$($T -c "import json;print(len(json.load(open('$A/pkg/llm_config.json'))['resolved']['choices']))" 2>/dev/null)
  echo "$n rc=$rc programs=$(ls $W/pkg/program 2>/dev/null | grep -c '\.loom$') choices base=$nb kb=$nr $(tr '\r' '\n' < $W/build.log 2>/dev/null | strings | grep -m1 'kernel library' | cut -c1-60)" >> $D/cards-kb/summary-kb.txt
done
cat $D/cards-kb/summary-kb.txt

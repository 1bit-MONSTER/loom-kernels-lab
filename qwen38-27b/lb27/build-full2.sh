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
# cl-loomfun LB27: full board cards (text + MTP draft (SPEC unset: build.py reads SPEC itself; HF_HUB_OFFLINE=1 keeps the drafter search from downloading), like the routed card 3e43d41d; vision off) for the files the stock kit
# builds (bucket 1), from the sparse header copies. CPU only, nice 19, no box. -> lb27/cards/<q>/pkg + summary-full2.txt
set -u; D=${WORK_DIR:-work}/cl-loomfun/lb27; K=$D/kit-stock; T=${WORK_DIR:-work}/cl-loom/loomroot/.tools/bin/python
REF=${WORK_DIR:-work}/cl-loomfun/opt27b/port-f7base/cfg.json; TOK=${WORK_DIR:-work}/cl-loomfun/opt27b/port-f7base/tok/tokenizer.json
mkdir -p $D/cards; : > $D/cards/summary-full2.txt
for q in $(grep " rc=0 " $D/builds/summary.txt | cut -d' ' -f1); do f=Qwen3.8-27B-$q.gguf; W=$D/cards/$q; rm -rf $W; mkdir -p $W/gguf $W/tok
  ln -s $D/sp/unsloth/$f $W/gguf/$f; cp $TOK $W/tok/
  slug=unsloth-Qwen3.8-27B-$q
  $T - "$D/builds/$q/cfg.json" "$REF" "$W/cfg.json" "$W/gguf/$f" "$slug" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); r = json.load(open(sys.argv[2]))
for k in ("draft", "mtp", "reference", "context_length", "mrope"):
    if k in r: c[k] = r[k]
c.pop("vision", None); c["gguf"] = sys.argv[4]; c["slug"] = sys.argv[5]
json.dump(c, open(sys.argv[3], "w"), indent=1, ensure_ascii=False)
PY
  ( cd $D && LOOM_ROOT=${WORK_DIR:-work}/cl-loom/loomroot VISION=0 HF_HUB_OFFLINE=1 FROM=build STOP_AFTER=build nice -n 19 \
      timeout 1200 $K/skills/loom-port-llm/port.sh unsloth/Qwen3.8-27B-GGUF:$f $W 8160 auto qwen3.8-27b-$(echo $q | tr A-Z a-z) > $W/port.log 2>&1 ); rc=$?
  nk=$(ls $W/pkg/program 2>/dev/null | grep -c "\.loom$"); dr=$($T -c "import json;print(json.load(open('$W/pkg/llm_config.json')).get('draft'))" 2>/dev/null)
  echo "$q rc=$rc programs=$nk draft=$dr $(tr '\r' '\n' < $W/port.log | strings | grep -m1 -E "kernel library|STOP" | cut -c1-80)" >> $D/cards/summary-full2.txt
done
cat $D/cards/summary-full2.txt

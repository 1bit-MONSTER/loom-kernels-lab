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
# cl-loomfun LB27: loom-draft cards whose lock binds a board file's exact bytes -> rebuilt with the stock kit (hrx-loom 0.3.0)
# from a fresh inspect of the SAME bytes + the card's name as slug (vision off, MTP if the GGUF has it), on a sparse header copy of the pinned GGUF. CPU only.
set -u; D=${WORK_DIR:-work}/cl-loomfun/lb27; K=$D/kit-stock; T=${WORK_DIR:-work}/cl-loom/loomroot/.tools/bin/python
mkdir -p $D/ld; : > $D/ld/summary.txt
for spec in "ggml-org-Qwen3.8-27B-loom e8435fea" "bartowski-Qwen3.8-27B-loom da867f10"; do set -- $spec; c=$1; W=$D/ld/$c; rm -rf $W; mkdir -p $W/src $W/gguf $W/tok
  rev=$(curl -sf "https://huggingface.co/api/models/loom-draft/$c" | $T -c "import json,sys;print(json.load(sys.stdin)['sha'])")
  for f in llm_config.json model.json model.json.lock tokenizer.json; do curl -sfL "https://huggingface.co/loom-draft/$c/resolve/$rev/$f" -o $W/src/$f || echo "no $f"; done
  read -r ckr ckv gg gsha <<< "$($T -c "
import json;l=json.load(open('$W/src/model.json.lock'));o=l['origins']['checkpoint'];r=o['requested']
f=[x for x in l['files'] if x['origin'].startswith('@checkpoint/') and x['origin'].endswith('.gguf') and 'mmproj' not in x['origin'].lower()][0]
print(r['repository'], (o.get('resolved') or {}).get('revision') or r['revision'], f['origin'][12:], f['sha256'])")"
  timeout 300 python3 $D/bin/sparse_gguf.py $ckr $ckv $gg $W/gguf/$gg > $W/sparse.log 2>&1
  ssha=$($T -c "import json;print(json.load(open('$W/gguf/$gg.sparse.json'))['sha256'])" 2>/dev/null)
  [ "$ssha" = "$gsha" ] || { echo "$c SHA-MISMATCH lock $gsha hf $ssha" >> $D/ld/summary.txt; continue; }
  cp $W/src/tokenizer.json $W/tok/
  ( cd $W && nice -n 19 $T $K/skills/loom-port-llm/starter/inspect_gguf.py $W/gguf/$gg cfg.json > inspect.log 2>&1 ) || { echo "$c INSPECT-FAIL" >> $D/ld/summary.txt; continue; }
  # the card's own llm_config.json has no tensor table and resolved no knowledge-base choices ({}): a fresh inspect of the
  # same bytes is the build config; the card's NAME is the slug (the stock kit's loom-kb has a node for bartowski's)
  $T - $W/cfg.json $c $W/src/llm_config.json > $W/chat-diff.txt <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); c["slug"] = sys.argv[2]; json.dump(c, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
a = json.load(open(sys.argv[3]))["chat"]; b = c["chat"]
print("chat keys differing (card vs inspect):", sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k)))
print("mtp:", c.get("mtp"))
PY
  mid=$($T -c "import json;print(json.load(open('$W/src/model.json'))['model']['id'])")
  ( cd $D && LOOM_ROOT=${WORK_DIR:-work}/cl-loom/loomroot VISION=0 HF_HUB_OFFLINE=1 FROM=build STOP_AFTER=build nice -n 19 \
      timeout 1200 $K/skills/loom-port-llm/port.sh $ckr:$gg $W 8160 auto $mid > $W/port.log 2>&1 ); rc=$?
  nk=$(ls $W/pkg/program 2>/dev/null | grep -c "\.loom$"); dr=$($T -c "import json;print(json.load(open('$W/pkg/llm_config.json')).get('draft'))" 2>/dev/null)
  echo "$c@$rev rc=$rc programs=$nk draft=$dr ck=$ckr@${ckv:0:8}:$gg sha=${gsha:0:12} $(tr '\r' '\n' < $W/port.log | strings | grep -m1 -E 'STOP|Error' | cut -c1-120)" >> $D/ld/summary.txt
done
cat $D/ld/summary.txt

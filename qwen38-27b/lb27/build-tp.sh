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
# cl-loomfun LB27: board cards for the remaining bucket-1 files (tp2.tsv: repo, full revision, file[,shard...], slug) with the
# stock kit, from sparse header copies; text + MTP when the GGUF has it (HF_HUB_OFFLINE=1: the drafter search cannot
# download), vision off. The tokenizer is unsloth's only when the file's GGUF vocab hashes the same (else VOCAB-DIFFERS).
# parameter/ links then point at ${WORK_DIR:-work}/cl-lb/models/<basename> (cl-lb fetches the real file there per ticket). CPU only.
set -u; D=${WORK_DIR:-work}/cl-loomfun/lb27; K=$D/kit-stock; T=${WORK_DIR:-work}/cl-loom/loomroot/.tools/bin/python
TOK=${WORK_DIR:-work}/cl-loomfun/opt27b/port-f7base/tok/tokenizer.json; REFV=$($T $D/bin/vocab_hash.py $D/sp/unsloth/Qwen3.8-27B-UD-Q4_K_XL.gguf)
mkdir -p $D/cards $D/sp/tp; : > $D/cards/summary-tp.txt
while IFS=$'\t' read -r repo rev files slug; do W=$D/cards/$slug; rm -rf $W; mkdir -p $W/gguf $W/tok
  ok=1; for f in ${files//,/ }; do b=$(basename $f); S=$D/sp/tp/${repo//\//--}--$b
    [ -f $S.sparse.json ] || timeout 600 python3 $D/bin/sparse_gguf.py $repo $rev $f $S > /dev/null 2>> $W/sparse.err || ok=0
    ln -s $S $W/gguf/$b; done
  [ $ok = 1 ] || { echo "$slug SPARSE-FAIL $(tail -1 $W/sparse.err)" >> $D/cards/summary-tp.txt; continue; }
  first=$(ls $W/gguf/*.gguf | head -1)
  vh=$($T $D/bin/vocab_hash.py $first 2>/dev/null)
  [ "$vh" = "$REFV" ] || { echo "$slug VOCAB-DIFFERS ($vh vs unsloth $REFV): needs its own tokenizer.json" >> $D/cards/summary-tp.txt; continue; }
  cp $TOK $W/tok/
  ( cd $W && nice -n 19 $T $K/skills/loom-port-llm/starter/inspect_gguf.py $first cfg.json > inspect.log 2>&1 ) || { echo "$slug INSPECT-FAIL $(tail -1 $W/inspect.log)" >> $D/cards/summary-tp.txt; continue; }
  $T -c "import json;c=json.load(open('$W/cfg.json'));c['slug']='$slug';c.pop('vision',None);json.dump(c,open('$W/cfg.json','w'),indent=1,ensure_ascii=False)"
  mid=$(echo $slug | tr A-Z a-z)
  ( cd $D && LOOM_ROOT=${WORK_DIR:-work}/cl-loom/loomroot VISION=0 HF_HUB_OFFLINE=1 FROM=build STOP_AFTER=build nice -n 19 \
      timeout 1200 $K/skills/loom-port-llm/port.sh $repo:$(basename $first) $W 8160 auto $mid > $W/port.log 2>&1 ); rc=$?
  if [ $rc = 0 ]; then for l in $W/pkg/parameter/*.gguf; do b=$(basename $l); rm -f $l; ln -s ${WORK_DIR:-work}/cl-lb/models/$b $l; done; fi
  nk=$(ls $W/pkg/program 2>/dev/null | grep -c "\.loom$"); dr=$($T -c "import json;print(json.load(open('$W/pkg/llm_config.json')).get('draft'))" 2>/dev/null)
  echo "$slug rc=$rc programs=$nk draft=$dr $repo@${rev:0:8}:$files $(tr '\r' '\n' < $W/port.log | strings | grep -m1 -E 'STOP|Error' | cut -c1-120)" >> $D/cards/summary-tp.txt
done < $D/tp2.tsv
cat $D/cards/summary-tp.txt

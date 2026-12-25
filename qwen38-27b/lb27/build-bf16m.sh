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
# cl-loomfun LB27: card for the MERGED BF16 single file the board's BF16 row uses (cl-i679's KLD reference copy; byte layout
# differs from unsloth's 2 shards). Built from the real file (only its header is read); parameter/ links stay on that path.
set -u; D=${WORK_DIR:-work}/cl-loomfun/lb27; K=$D/kit-stock; T=${WORK_DIR:-work}/cl-loom/loomroot/.tools/bin/python
G=${WORK_DIR:-work}/cl-i679/models/q38-27b-kld/Qwen3.8-27B-BF16.gguf; slug=unsloth-Qwen3.8-27B-BF16-merged; W=$D/cards/$slug
rm -rf $W; mkdir -p $W/gguf $W/tok; ln -s $G $W/gguf/Qwen3.8-27B-BF16.gguf
[ "$($T $D/bin/vocab_hash.py $G)" = "$($T $D/bin/vocab_hash.py $D/sp/unsloth/Qwen3.8-27B-UD-Q4_K_XL.gguf)" ] || { echo "VOCAB-DIFFERS"; exit 3; }
cp ${WORK_DIR:-work}/cl-loomfun/opt27b/port-f7base/tok/tokenizer.json $W/tok/
( cd $W && nice -n 19 $T $K/skills/loom-port-llm/starter/inspect_gguf.py $W/gguf/Qwen3.8-27B-BF16.gguf cfg.json > inspect.log 2>&1 ) || { echo INSPECT-FAIL; exit 3; }
$T -c "import json;c=json.load(open('$W/cfg.json'));c['slug']='$slug';c.pop('vision',None);json.dump(c,open('$W/cfg.json','w'),indent=1,ensure_ascii=False)"
( cd $D && LOOM_ROOT=${WORK_DIR:-work}/cl-loom/loomroot VISION=0 HF_HUB_OFFLINE=1 FROM=build STOP_AFTER=build nice -n 19 \
    timeout 1200 $K/skills/loom-port-llm/port.sh unsloth/Qwen3.8-27B-GGUF:Qwen3.8-27B-BF16.gguf $W 8160 auto qwen3.8-27b-bf16 > $W/port.log 2>&1 ); rc=$?
echo "build rc=$rc draft=$($T -c "import json;print(json.load(open('$W/pkg/llm_config.json')).get('draft'))" 2>/dev/null) parameter -> $(readlink $W/pkg/parameter/*.gguf)"
sha=$(nice -n 19 sha256sum $G | cut -d' ' -f1); echo "$sha $(stat -c %s $G) local:$G (merged from unsloth/Qwen3.8-27B-GGUF@4af51b35 BF16 2 shards)" > $W/EXPECTED; cat $W/EXPECTED

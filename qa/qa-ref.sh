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
# cl-i679, 95 % audit: the same KLD harness as qa-i679.sh (cl-hf's llama-perplexity, 16 x 512 wikitext-2, -t 8, nice 19 +
# thermal-run), but the full-precision REFERENCE is a published BF16 GGUF instead of our own conversion. For rows whose
# own-converter reference is suspect (GLM-4.7-Flash 11-29: PPL(base) 11.78 > PPL(Q) 9.16, 99.9 % KLD 24.2, converter warned
# "Duplicated key deepseek2.expert_count"). Waits for qa-i679.sh to finish (one heavy CPU job of mine at a time).
# qa-ref.list lines: <row> <file repo> <file rev> <file glob> <ref repo> <ref rev> <ref glob>
set -u
D=${WORK_DIR:-work}/cl-i679/qa; cd $D; H=${WORK_DIR:-work}/cl-hf
B=$H/zaya/bin/pin; TR=${THERMAL_RUN:-thermal-run.sh}; PY=$H/bm15/venv/bin/python; T=$H/zaya/wiki.test.raw
export HF_HOME=$D/hfhome PYTHONDONTWRITEBYTECODE=1
R=$D/qa-ref.tsv; L=$D/qa.log
[ -f $R ] || printf 'repo\tfile\tfile_repo@rev\tref_repo@rev\tkld\ttop1\tppl_q\tppl_ref\tnote\n' > $R
while ps -eo args | grep -q '^bash qa-i679.sh'; do sleep 120; done
while read -r repo frepo frev file rrepo rrev rglob; do
  [ -z "$repo" ] || [ "${repo:0:1}" = "#" ] && continue; grep -q "^$repo	" $R && continue
  until [ $(df --output=avail -B1G /data | tail -1) -ge 230 ]; do sleep 300; done   # ~80 GB transient, floor 150
  W=$D/ref-$repo; mkdir -p $W; cd $W
  echo "$(date +%T) $repo: REF $rrepo@${rrev:0:8} $rglob; tested $frepo@${frev:0:8} $file" >> $L
  $PY -c "import sys;from huggingface_hub import snapshot_download as s;s(sys.argv[1],revision=sys.argv[2],local_dir='ref',allow_patterns=[sys.argv[3]])" "$rrepo" "$rrev" "$rglob" > dl.log 2>&1
  $PY -c "import sys;from huggingface_hub import snapshot_download as s;s(sys.argv[1],revision=sys.argv[2],local_dir='ours',allow_patterns=[sys.argv[3]])" "$frepo" "$frev" "$file" >> dl.log 2>&1
  rm=$(find ref -name '*.gguf' | sort | head -1); m=$(find ours -name '*.gguf' | sort | head -1)
  if [ -z "$rm" ] || [ -z "$m" ]; then printf '%s\t%s\t%s@%s\t%s@%s\t-\t-\t-\t-\tdownload failed\n' $repo "$file" $frepo ${frev:0:8} $rrepo ${rrev:0:8} >> $R; cd $D; rm -rf $W; continue; fi
  sha=$(sha256sum "$m" | cut -c1-12)
  $TR $B/llama-perplexity -m "$rm" -f $T -c 512 --chunks 16 -b 512 -ub 512 -t 8 --kl-divergence-base base.kld > base.log 2>&1
  pref=$(grep -E 'Final estimate: PPL' base.log | grep -oE 'PPL = [0-9.]+' | cut -d' ' -f3); rm -rf ref
  $TR $B/llama-perplexity -m "$m" -f $T -c 512 --chunks 16 -b 512 -ub 512 -t 8 --kl-divergence-base base.kld --kl-divergence > kld.log 2>&1
  k=$(grep -E '^Mean +KLD:' kld.log | awk '{print $3}'); t=$(grep -E '^Same top p:' kld.log | awk '{print $4}'); pq=$(grep -E '^Mean PPL\(Q\) +:' kld.log | awk '{print $4}')
  printf '%s\t%s\t%s@%s\t%s@%s\t%s\t%s\t%s\t%s\tsha256 %s\n' $repo "$file" $frepo ${frev:0:8} $rrepo ${rrev:0:8} "${k:--}" "${t:--}" "${pq:--}" "${pref:--}" $sha >> $R
  echo "$(date +%T) $repo (ref GGUF): KLD ${k:--} top1 ${t:--}" >> $L
  mkdir -p $D/logs/ref-$repo; cp base.log kld.log dl.log $D/logs/ref-$repo/; cd $D; rm -rf $W
done < $D/qa-ref.list
echo "$(date +%T) QA-REF DONE" >> $L

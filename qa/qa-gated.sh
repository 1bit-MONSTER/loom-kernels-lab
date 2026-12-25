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
# cl-i679's share of cl-hf's 95 % audit, GATED-repo copy (qa-gated.list) (owner rule 2026-11-29: a repo's advertised peak quant must measure >= 95 % same
# top-1 vs full precision; split agreed in the brief CL-HF-FROM-CL-I679.md). Same harness as cl-hf's qa-run3.sh, with
# cl-hf's tools used read-only: upstream safetensors at the current revision -> BF16 GGUF (fork converter) -> BF16 logits,
# 16 x 512 wikitext-2 windows -> the tested file's KLD / same top-1. Box CPU, OUTSIDE box-hold, one model at a time,
# nice 19 + thermal-run, 8 threads, >= 16 GB RAM free after; starts an item only at >= 175 GB free on /data (floor 150).
# qa-i679.list lines: <audit row repo> <file repo> <file revision> <file name or shard glob> <upstream full-precision repo>
set -u
D=${WORK_DIR:-work}/cl-i679/qa; mkdir -p $D; cd $D; H=${WORK_DIR:-work}/cl-hf
B=$H/zaya/bin/pin; TR=${THERMAL_RUN:-thermal-run.sh}; PY=$H/bm15/venv/bin/python; CONV=${CONV:-$H/bm15/conv};   # CONV=${WORK_DIR:-work}/cl-i679/qa/conv: cl-hf's converter + the gpt-neox rotary_pct fix (transformers 5)
 T=$H/zaya/wiki.test.raw
export HF_HOME=$D/hfhome PYTHONDONTWRITEBYTECODE=1   # cl-hf's tools are used read-only: no .pyc writes into their tree
R=$D/qa.tsv; L=$D/qa.log
# GATED copy (orchestrator 11-29: Google's Gemma licence accepted): HF_TOKEN comes from qa-gated-start.sh's stdin, never a
# command line or a file. Waits for my other runs (one heavy CPU job of mine at a time).
while ps -eo args | grep -q -E '^bash (qa-i679|qa-ref)\.sh'; do sleep 120; done
[ -f $R ] || printf 'repo\tfile\tfile_repo@rev\tupstream\trev\tkld\ttop1\tppl_q\tppl_ref\tnote\n' > $R
ram_ok() { a=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo); [ "$a" -ge $(( $1 + 16 )) ]; }
# an item starts only if /data stays >= 180 GB free (cl-hf's disk_ok) after its transient: 2x the upstream safetensors + 10
need_gb() { $PY -c "import sys;from huggingface_hub import HfApi;i=HfApi().model_info(sys.argv[1],files_metadata=True);print(int(2*sum((s.size or 0) for s in i.siblings if s.rfilename.endswith('.safetensors'))/2**30)+10)" "$1" 2>/dev/null || echo 999; }
# floor: 180 while cl-hf's queue runs (its own disk_ok), else the box floor 150 (orchestrator 11-29: keep /data >= 150)
floor() { if ps -eo args | grep -q '^bash qa-run3.sh'; then echo 180; else echo 150; fi; }
disk_ok() { [ $(( $(df --output=avail -B1G /data | tail -1) - ${1:-0} )) -ge $(floor) ]; }
while read -r repo frepo frev file up; do
  [ -z "$repo" ] || [ "${repo:0:1}" = "#" ] && continue; grep -q "^$repo	" $R && continue
  ng=$(need_gb "$up"); until disk_ok $ng; do sleep 300; done
  W=$D/$repo; mkdir -p $W; cd $W
  # a branch name resolves to its commit, so the row names the exact file bytes
  [ ${#frev} = 40 ] || frev=$($PY -c "import sys;from huggingface_hub import HfApi;print(HfApi().model_info(sys.argv[1],revision=sys.argv[2]).sha)" "$frepo" "$frev" 2>/dev/null)
  rev=$($PY -c "import sys;from huggingface_hub import HfApi;print(HfApi().model_info(sys.argv[1]).sha)" "$up" 2>/dev/null)
  if [ -z "$rev" ]; then printf '%s\t%s\t%s@%s\t%s\t-\t-\t-\t-\t-\tupstream not accessible (gated?)\n' $repo "$file" $frepo ${frev:0:8} $up >> $R; cd $D; rm -rf $W; continue; fi
  echo "$(date +%T) $repo: $up @ ${rev:0:8}; tested file $frepo@${frev:0:8} $file" >> $L
  $PY -c "import sys;from huggingface_hub import snapshot_download as s;s(sys.argv[1],revision=sys.argv[2],local_dir='hf',allow_patterns=['*.json','*.safetensors','*.model','*.txt','*.py','tokenizer*'])" "$up" "$rev" > dl.log 2>&1
  $PY -c "import sys;from huggingface_hub import snapshot_download as s;s(sys.argv[1],revision=sys.argv[2],local_dir='ours',allow_patterns=[sys.argv[3]])" "$frepo" "$frev" "$file" >> dl.log 2>&1
  m=$(ls ours/$file 2>/dev/null | sort | head -1)
  if [ -z "$m" ]; then printf '%s\t%s\t%s@%s\t%s\t%s\t-\t-\t-\t-\ttested file not downloaded: %s\n' $repo "$file" $frepo ${frev:0:8} $up ${rev:0:8} "$(tail -1 dl.log | cut -c1-80)" >> $R; cd $D; rm -rf $W; continue; fi
  sha=$(sha256sum "$m" | cut -c1-12)
  until ram_ok 12; do sleep 60; done
  $TR $PY $CONV/convert_hf_to_gguf.py hf --outtype bf16 --outfile ref-bf16.gguf > conv.log 2>&1
  if [ ! -s ref-bf16.gguf ]; then printf '%s\t%s\t%s@%s\t%s\t%s\t-\t-\t-\t-\tconvert failed: %s\n' $repo "$file" $frepo ${frev:0:8} $up ${rev:0:8} "$(tail -1 conv.log | cut -c1-80)" >> $R; mkdir -p $D/logs/$repo; cp conv.log $D/logs/$repo/; cd $D; rm -rf $W; continue; fi
  rm -rf hf   # the safetensors are not needed after the conversion: frees their space before the long steps
  $TR $B/llama-perplexity -m ref-bf16.gguf -f $T -c 512 --chunks 16 -b 512 -ub 512 -t 8 --kl-divergence-base base.kld > base.log 2>&1
  pref=$(grep -E 'Final estimate: PPL' base.log | grep -oE 'PPL = [0-9.]+' | cut -d' ' -f3)
  rm -f ref-bf16.gguf
  $TR $B/llama-perplexity -m "$m" -f $T -c 512 --chunks 16 -b 512 -ub 512 -t 8 --kl-divergence-base base.kld --kl-divergence > kld.log 2>&1
  k=$(grep -E '^Mean +KLD:' kld.log | awk '{print $3}'); t=$(grep -E '^Same top p:' kld.log | awk '{print $4}'); pq=$(grep -E '^Mean PPL\(Q\) +:' kld.log | awk '{print $4}')
  note="sha256 $sha"; [ -z "$k" ] && note="$note; kld failed: $(grep -m1 -i -E 'error|failed|mismatch' kld.log base.log | cut -c1-80)"
  printf '%s\t%s\t%s@%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' $repo "$file" $frepo ${frev:0:8} $up ${rev:0:8} "${k:--}" "${t:--}" "${pq:--}" "${pref:--}" "$note" >> $R
  echo "$(date +%T) $repo: KLD ${k:--} top1 ${t:--}" >> $L
  mkdir -p $D/logs/$repo; cp base.log kld.log conv.log dl.log $D/logs/$repo/ 2>/dev/null; cd $D; rm -rf $W
done < $D/qa-gated.list
echo "$(date +%T) QA-GATED DONE" >> $L

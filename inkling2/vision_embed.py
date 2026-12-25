#!/usr/bin/env python3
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
# Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific
# language governing permissions and limitations under the License.
"""Inkling-2-Mini vision, dispatch side: rewrite an r8-layout card's llm.loom so @g_embed takes image rows.

The card's g_embed is the loom-skills kit's generated kernel (72 groups of 32, q8_0 token table). This applies the kit's
VISION form (starter/gen_llm.py ids_prelude / ids_load / FEATURE_FLAG / FEATURE_PICK): in an epoch with media (metadata
word 2 set by control.loom) the input buffer is the host's packet of 8-word records followed by F32 feature rows; a live
input whose record word 1 (feature byte offset) is nonzero takes that row instead of its token embedding.
Inkling-specific (upstream llama.cpp src/models/inkling2.cpp: "do not normalize raw embeddings input (i.e. encoded image
embeddings)"): text rows get rmsnorm(e) * token_embd_norm, image rows enter the trunk RAW. The card writes h =
rmsnorm(x) * w and then copies h -> x (the residual), so for an image row h takes the raw row.
Only g_embed reads the input buffer (both launches, @llm_advance and @llm_verify, get %metadata and %info added); text-only
epochs (word 2 = 0) read ids with stride 1 exactly as before.
usage: vision_embed.py IN_llm.loom OUT_llm.loom"""
import re, sys

src = open(sys.argv[1]).read()
HG = 72
start = src.index('kernel.def export("g_embed") @g_embed(')
end = src.index("kernel.return\n}\n", start) + len("kernel.return\n}\n")
k = src[start:end]

def sub(old, new, text, count=1):
    assert text.count(old) >= 1, f"anchor not found: {old[:80]!r}"
    return text.replace(old, new, count)

k = sub("launch(%tokens_arg: index, %ids: buffer, %table: buffer,",
        "launch(%tokens_arg: index, %ids: buffer, %meta: buffer, %tinfo: buffer, %table: buffer,", k)
PRELUDE = """  %meta_view = buffer.view %meta[%zero] : buffer -> view<4xi32>
  %mixed_word = view.load %meta_view[2] : view<4xi32> -> i32
  %mixed_zero = scalar.constant 0 : i32
  %mixed = scalar.cmpi ne, %mixed_word, %mixed_zero : i32
  %stride_one = index.constant 1 : index
  %stride_eight = index.constant 8 : index
  %id_stride = scf.select %mixed, %stride_eight, %stride_one : index
  %n_ids = index.mul %tokens, %id_stride : index
  %ids_flat = buffer.view %ids[%zero] : buffer -> view<[%n_ids]xi32>
  %raw_e0 = index.mul %token, %id_stride : index
  %raw_e = index.assume %raw_e0 [lt(%raw_e0, %n_ids)] : index
  %raw = view.load %ids_flat[%raw_e] : view<[%n_ids]xi32> -> i32
  %feat_word = scf.if %mixed -> (i32) {
    %fw_e0 = index.mul %token, %id_stride : index
    %fw_e1 = index.add %fw_e0, %stride_one : index
    %fw_e = index.assume %fw_e1 [lt(%fw_e1, %n_ids)] : index
    %fw = view.load %ids_flat[%fw_e] : view<[%n_ids]xi32> -> i32
    scf.yield %fw : i32
  } else {
    scf.yield %mixed_zero : i32
  }
  // padding tokens of the epoch shape read stale records: only live inputs carry features
  %tinfo_view = buffer.view %tinfo[%zero] : buffer -> view<[%tokens]x4xi32>
  %live_word = view.load %tinfo_view[%token, 2] : view<[%tokens]x4xi32> -> i32
  %is_live = scalar.cmpi ne, %live_word, %mixed_zero : i32
  %has_feat = scalar.cmpi ne, %feat_word, %mixed_zero : i32
  %is_feat = scalar.andi %has_feat, %is_live : i1
  %feat_one_byte = index.constant 1 : offset
"""
k = sub("""  %ids_view = buffer.view %ids[%zero] : buffer -> view<[%tokens]xi32>
  %raw = view.load %ids_view[%token] : view<[%tokens]xi32> -> i32
""", PRELUDE, k)
PICK = f"""    %vv = scf.if %is_feat -> (vector<32xf32>) {{
      %fb_lane = index.assume %lane [range(%lane, 0, {HG - 1})] : index
      %fo_u = scalar.maxsi %feat_word, %mixed_zero : i32
      %fo_i = index.cast %fo_u : i32 to index
      %fo = index.scale %fo_i, %feat_one_byte : index, offset -> offset
      %fview = buffer.view %ids[%fo] : buffer -> view<{HG}x32xf32>
      %fv = vector.load %fview[%fb_lane, %c0] : view<{HG}x32xf32> -> vector<32xf32>
      scf.yield %fv : vector<32xf32>
    }} else {{
      scf.yield %v : vector<32xf32>
    }}
    scf.yield %vv : vector<32xf32>
"""
k = sub("""    %v = func.call @g_q8_0_values(%table, %origin, %within) : (buffer, offset, index) -> (vector<32xf32>)
    scf.yield %v : vector<32xf32>
""", """    %v = func.call @g_q8_0_values(%table, %origin, %within) : (buffer, offset, index) -> (vector<32xf32>)
""" + PICK, k)
# image rows skip token_embd_norm: h (copied to the residual x after this kernel) takes the raw row
k = sub("""    %hv = vector.mulf %n2, %weights : vector<32xf32>
    vector.store %hv, %h_view""", """    %hv_text = vector.mulf %n2, %weights : vector<32xf32>
    %hv = scf.if %is_feat -> (vector<32xf32>) {
      scf.yield %normalized : vector<32xf32>
    } else {
      scf.yield %hv_text : vector<32xf32>
    }
    vector.store %hv, %h_view""", k)
src = src[:start] + k + src[end:]
old_launch = "kernel.launch @g_embed[%t](%t, %tokens, %embedding, %tok_norm, %x, %h) : [index](index, buffer, view<492106752xi8>, view<2304xf32>, buffer, buffer)"
new_launch = "kernel.launch @g_embed[%t](%t, %tokens, %metadata, %info, %embedding, %tok_norm, %x, %h) : [index](index, buffer, buffer, buffer, view<492106752xi8>, view<2304xf32>, buffer, buffer)"
n = src.count(old_launch); assert n == 2, f"expected 2 g_embed launches, found {n}"
src = src.replace(old_launch, new_launch)
open(sys.argv[2], "w").write(src)
print(f"g_embed: VISION form ({len(k)} chars), 2 launches rewritten")

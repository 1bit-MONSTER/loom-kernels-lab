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
"""cl-loomfun LB27: cards-map.json for cl-lb (their row ids from q38-meta.json -> our card), matched by EXACT sha256 of the
bytes each card was built for (card/EXPECTED). state: built (not gated) until a gate row exists. Rows with no card are listed
with the reason, so cl-lb sees every board row."""
import glob, json, os
L = "work/cl-loomfun/lb27"; KIT = "d630a7c1d"   # loom-skills origin/main the cards were generated with
meta = json.load(open("work/cl-lb/bin/q38-meta.json"))
by_sha = {}
for W in sorted(glob.glob(L + "/cards/*")) + sorted(glob.glob(L + "/ld/*-loom")):
    if not os.path.isdir(W + "/pkg/program") or not os.path.exists(W + "/EXPECTED"): continue
    first = open(W + "/EXPECTED").readline().split()
    by_sha.setdefault(first[0], []).append(W)
notbuilt = {"Dirk-Qwen3.8-27B-UD-Q4_K_M.gguf": "chat template not derivable by the kit (appends a fixed instruction after the system message); hand-filled chat block pending (cl-loomfun)",
            "Dirk-Qwen3.8-27B-UD-Q4_K_XL.gguf": "same as Dirk UD-Q4_K_M"}
out, miss = {}, []
for r in meta:
    if r.get("kind") != "gguf": continue
    ws = by_sha.get(r.get("sha256") or "")
    if not ws and r["id"] == "q38-unsloth-BF16" and os.path.isdir(L + "/cards/unsloth-Qwen3.8-27B-BF16-merged/pkg/program"):
        ws = [L + "/cards/unsloth-Qwen3.8-27B-BF16-merged"]   # the row has no sha: its speed row uses cl-i679's MERGED copy
    if ws:
        W = ws[0]
        c = json.load(open(W + "/pkg/llm_config.json")); d = c.get("draft")
        trail = "system_trail_on" in open(W + "/pkg/program/control.loom").read()
        out[r["id"]] = {"card": W + "/pkg", "preset": "chat", "kit": KIT + (" + cl-loomfun kit-family chat system_trail/tools_suffix_on (not stock)" if trail else ""), "state": "built",
                        "draft": (f"mtp depth {d['depth']}" + (" + head_weights" if d.get("head_policy") else "")) if d else "none",
                        "expected": W[:0] + open(W + "/EXPECTED").read().split()[0],
                        "b_arm": (L + "/cards-kb/" + os.path.basename(W) + "/pkg") if os.path.isdir(L + "/cards-kb/" + os.path.basename(W) + "/pkg/program") else None,
                        "start_from": ("loom-draft/" + os.path.basename(W) + "@" + {"bartowski-Qwen3.8-27B-loom": "da867f10", "ggml-org-Qwen3.8-27B-loom": "e8435fea"}[os.path.basename(W)]) if "/ld/" in W else None}
    else:
        miss.append((r["id"], r["file"], notbuilt.get(r["file"], "bucket 2: the stock kit lacks a tensor format (LB27-COVERAGE.md)")))
json.dump({"_note": "cl-loomfun LB27 cards; matched by exact sha256; state built = stock-kit baseline, NOT gated, NOT optimized", "rows": out,
           "no_card": {i: {"file": f, "why": w} for i, f, w in miss}}, open(L + "/cards-map.json", "w"), indent=1)
print(len(out), "rows mapped,", len(miss), "without a card")
for i, f, w in miss: print("  no card:", i, "-", w[:60])

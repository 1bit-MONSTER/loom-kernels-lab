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
"""cl-nvfp4 QUASAR port step 1 (owner 27 Nov): the loom-port-llm starter builds PLANAR safetensors cards only for the Quark
convention (X.weight U8 [N,K/2] + X.weight_scale U8 E8M0 [N,K/32]). This writes a starter header DUMP of a QUASAR-QAT
compressed-tensors NVFP4 checkpoint in that shape, so `inspect_safetensors.py DUMP cfg.json` + `build.py` emit a planar card
at the model's own geometry; splice_nvidia_q38.py --profile quasar then rebinds it to the real tensors (weight_packed,
E4M3 per 16 weight_scale, weight_global_scale). Header + small files only (no weights). The intermediate card is never served.
usage: quasar_as_quark_dump.py <repo> <revision> <out dump.json>"""
import json, os, sys
K = os.environ.get("LOOM_STARTER", "loom-port-llm/starter")
sys.path.insert(0, K)
import inspect_safetensors as ist   # noqa: E402

repo, rev, out = sys.argv[1:4]
src = ist.load_source(repo, rev); d = src.dump()
H = d["header"]; new = {}; n = {"weight": 0, "scale": 0, "global dropped": 0, "input dropped": 0}
for name, t in H.items():
    if name.endswith(".weight_packed"):
        stem = name[: -len(".weight_packed")]; rows, half = t["shape"]; k = half * 2
        sc = H.get(stem + ".weight_scale")
        assert t["dtype"] == "U8" and sc and sc["dtype"] == "F8_E4M3" and sc["shape"] == [rows, k // 16], (name, t, sc)
        new[stem + ".weight"] = dict(t)
        new[stem + ".weight_scale"] = {"dtype": "U8", "shape": [rows, k // 32], "bytes": rows * k // 32}   # Quark-shaped stand-in
        n["weight"] += 1; n["scale"] += 1
    elif name.endswith(".weight_scale") and (name[: -len(".weight_scale")] + ".weight_packed") in H:
        continue
    elif name.endswith(".weight_global_scale"):
        n["global dropped"] += 1
    elif name.endswith(".input_global_scale"):
        n["input dropped"] += 1
    else:
        new[name] = t
d["header"] = new
qc = d["config"].get("quantization_config") or (d["config"].get("text_config") or {}).get("quantization_config")
assert qc and qc.get("format") == "nvfp4-pack-quantized", "not a compressed-tensors NVFP4 checkpoint"
ign = qc.get("ignore") or []
d["config"]["quantization_config"] = {"quant_method": "quark", "exclude": [i for i in ign if not i.startswith("re:")],
                                      "cl_nvfp4_source": {"format": qc.get("format"), "repo": repo, "revision": rev}}
d.setdefault("origin", {})["cl_nvfp4_note"] = "Quark-shaped stand-in of a compressed-tensors NVFP4 checkpoint (quasar_as_quark_dump.py)"
json.dump(d, open(out, "w"))
print("ok", n, "tensors", len(new))

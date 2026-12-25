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
"""cl-nvfp4 M4(b): assemble the Qwen3.8-27B-NVFP4-native card (TEXT ONLY for now) from the loom-fun Quark-MXFP4 card (MIT)
+ splice_nvidia_q38.py. Weights = nvidia/Qwen3.8-27B-NVFP4 @482ca0f3 as published (3 shards, lock = HF lfs sha256).
Vision binds unchanged: the 222 vision tensors whose program views are F32 (biases, norms, pos_embed) are exactly the keys
vision_weights.loom widens BF16 -> F32 at load (lossless), and nvidia publishes them BF16 like Quark; the 111 vision
matrices are BF16 with equal sizes in both (checked on the headers, 27 Nov). Vision is untested on a device yet. Box-only card: its llm.loom carries private loom-kernels code.
usage: package_q38_nvidia.py <Quark card dir> <out dir>"""
import json, os, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SRC, OUT = sys.argv[1], sys.argv[2]
PROFILE = sys.argv[sys.argv.index("--profile") + 1] if "--profile" in sys.argv else "nvidia"   # nvidia | quasar
REV = "482ca0f3832238542f8f5295dde86b5f22711d80"
SHARDS = [("model-00001-of-00003.safetensors", 9965652544, "7d0fd155118901373eb0fd13ed3aae68f95be747bc205be72ebc41739c25ee80"),
          ("model-00002-of-00003.safetensors", 9985757064, "98a7e9486baa860c792c9463a770cb9d017696bdd17606300a5b9334149f4c27"),
          ("model-00003-of-00003.safetensors", 1970287672, "0506ad35dc21469708e7813bd76c592cef08bd0317b4a1fe899745ebe2435271")]
shutil.copytree(SRC, OUT, ignore=shutil.ignore_patterns(".git", "parameter", "gen", "REPORT.md", "README.md"))
if PROFILE == "quasar4b":   # QUASAR-QAT/Qwen3.5-4B-QUASAR-NVFP4: SRC = the starter-built planar 4B card (quasar_as_quark_dump.py + patch 0003)
    REV = "e75e3cb55447ad2e3b6a47d50083bf60e605e3a3"; REPO = "QUASAR-QAT/Qwen3.5-4B-QUASAR-NVFP4"
    SHARDS = [("model.safetensors", 4194968256, "5f1dae26d1f65976645e91efaee367ad738f45fc55f1be4c93b2324f335d11e9")]
    MID, MNAME = "Qwen3.5-4B-QUASAR-NVFP4-native", "Qwen3.5-4B QUASAR NVFP4 QAT (as published; Loom)"
elif PROFILE == "quasar":   # QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 (compressed-tensors, owner 27 Nov)
    REV = "a07bf63ed441cfa8b58731c2ad1ff60fe243ce91"; REPO = "QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4"
    SHARDS = [("model-00001-of-00005.safetensors", 2542796928, "54d83c1d36631de231876217a8e0c2483eccee8746369a482b79442bdfc5d958"),
              ("model-00002-of-00005.safetensors", 4972421472, "bb5c367ac5ba8b2ab68f07b9719f1c3ac528ada98c26523be6e2c07f82e299bc"),
              ("model-00003-of-00005.safetensors", 4979962888, "6bfa358557579f538682984a667e243a72ab361d50c583fbf06ba3148653fda1"),
              ("model-00004-of-00005.safetensors", 4977289272, "260822c66711e7fbd9df0f96b0da0b54b01c2bd77612911885b33f88f18003d7"),
              ("model-00005-of-00005.safetensors", 3086810776, "08e4c9bcd8ca371240cae47c98e5e1a499a14caeab5ee2ca4a0a07c24c69a24b")]
    MID, MNAME = "Qwen3.8-27B-QUASAR-NVFP4-native", "Qwen3.8-27B QUASAR NVFP4 QAT (as published; Loom)"
else:
    REPO = "nvidia/Qwen3.8-27B-NVFP4"; MID, MNAME = "Qwen3.8-27B-NVFP4-native", "Qwen3.8-27B NVFP4 (nvidia, as published; Loom)"
subprocess.run([sys.executable, os.path.join(HERE, "splice_nvidia_q38.py"), os.path.join(SRC, "program", "llm.loom"),
                os.path.join(OUT, "program", "llm.loom"), "--profile", "quasar" if PROFILE.startswith("quasar") else PROFILE], check=True, stdout=subprocess.DEVNULL)
mp = os.path.join(OUT, "model.json"); m = json.load(open(mp))
m["model"] = {"id": MID, "name": MNAME}
ch = m["variants"]["gguf"]["services"]["chat"]
files = [{"path": f"parameter/{f}", "format": "safetensors", "origin": f"@checkpoint/{f}"} for f, _, _ in SHARDS]
for part in ch["parameters"].values(): part["files"] = [dict(f) for f in files]   # model + vision (same shards)
m["origins"] = {"checkpoint": {"kind": "hf", "repository": REPO, "revision": REV}}
e = json.loads(json.dumps(m["presets"]["chat"])); e["execution"].update({"rows": 1, "context_capacity": 32768}); m["presets"]["ab"] = e
json.dump(m, open(mp, "w"), indent=1)
lp = os.path.join(OUT, "model.json.lock")
lk = json.load(open(lp)) if os.path.exists(lp) else {"schema_version": 2, "scope": "assets"}   # a starter-built card has no lock yet
lk["origins"] = {"checkpoint": {"requested": m["origins"]["checkpoint"], "resolved": {"revision": REV}}}
lk["files"] = [{"origin": f"@checkpoint/{f}", "size": z, "sha256": h} for f, z, h in SHARDS]
json.dump(lk, open(lp, "w"), indent=1)
open(os.path.join(OUT, "CARD_REVISION"), "w").write(f"cl-nvfp4 M4(b): loom-fun Quark-MXFP4 Qwen3.8-27B card + loom-kernels qwen38/ splice -> {REPO}@{REV[:8]} as published ({PROFILE} profile)\n")
print("ok", OUT)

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
"""Assemble the vision-enabled Inkling-2-Mini Loom card from the published text card (1bit-MONSTER/Inkling-2-Mini-loom, r8
programs on unsloth's mainline GGUF) - offline, CPU only:
  1. copy the card (parameter links kept as links),
  2. program/llm.loom     <- vision_embed.py  (@g_embed takes image rows; image rows skip token_embd_norm),
  3. program/control.loom <- vision_control.py (image parts with Inkling's markers),
  4. the kit's build_vision.write_component: program/vision_{encoder,prepare,stages,control}.loom, the image component, the
     projector as the `vision` parameter scope,
  5. the projector's origin = unsloth/Inkling-2-Mini-GGUF @ the card's pinned revision, mmproj-BF16.gguf (Apache-2.0, the
     checkpoint's own repo), and its size + sha256 in model.json.lock.
usage: assemble_vision_card.py KIT_VISION_DIR SRC_CARD MMPROJ.gguf OUT_CARD"""
import hashlib, json, os, shutil, subprocess, sys
kit, src, mmproj, out = sys.argv[1:5]
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(kit))
import build_vision as BV   # noqa: E402
import encoder as EN        # noqa: E402

if os.path.exists(out):
    sys.exit(f"{out} exists; remove it first")
shutil.copytree(src, out, symlinks=True)
prog = os.path.join(out, "program")
subprocess.run([sys.executable, os.path.join(here, "vision_embed.py"), os.path.join(src, "program", "llm.loom"),
                os.path.join(prog, "llm.loom")], check=True)
subprocess.run([sys.executable, os.path.join(here, "vision_control.py"), kit, mmproj, os.path.join(src, "program", "control.loom"),
                os.path.join(prog, "control.loom")], check=True)
vc = EN.config(mmproj)
vcfg = {"mmproj": mmproj, "family": "inkling2v"}
card = json.load(open(os.path.join(out, "model.json")))
card = BV.write_component(out, card, vcfg, vc)
name = os.path.basename(mmproj)
vis = card["variants"]["gguf"]["services"]["chat"]["parameters"]["vision"]["files"][0]
vis["origin"] = "@checkpoint/mmproj-BF16.gguf"
json.dump(card, open(os.path.join(out, "model.json"), "w"), indent=2)
lock = json.load(open(os.path.join(out, "model.json.lock")))
h = hashlib.sha256()
with open(mmproj, "rb") as f:
    for b in iter(lambda: f.read(1 << 22), b""):
        h.update(b)
lock["files"] = [x for x in lock["files"] if x.get("origin") != "@checkpoint/mmproj-BF16.gguf"]
lock["files"].append({"origin": "@checkpoint/mmproj-BF16.gguf", "size": os.path.getsize(mmproj), "sha256": h.hexdigest()})
json.dump(lock, open(os.path.join(out, "model.json.lock"), "w"), indent=2)
print(f"vision card -> {out}: image component, vision scope {name} ({os.path.getsize(mmproj)} B, sha {h.hexdigest()[:16]})")
for f in sorted(os.listdir(prog)):
    print(f"  program/{f} {os.path.getsize(os.path.join(prog, f))} B")

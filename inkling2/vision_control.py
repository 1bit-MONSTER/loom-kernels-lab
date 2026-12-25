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
"""Inkling-2-Mini vision, chat side: add image parts to an r8-layout card's control.loom with the loom-skills kit's
build_vision.patch_control (kit branch cl-loomfun/inkling2v: the inkling2v family + pad-not-resize geometry).

The r8 control program carries the kit's generic chat machinery, so it patches as a custom-chat kit with end_states
"format" (the card's own chat_end finishes). An image renders as upstream llama.cpp mtmd does for Inkling: its own user
message, `<|end_message|><|message_user|><|content_image|>` + the image rows + `<|end_message|><|message_user|><|content_text|>`.
usage: vision_control.py KIT_VISION_DIR MMPROJ.gguf IN_control.loom OUT_control.loom"""
import os, sys
kit, mmproj, src, dst = sys.argv[1:5]
sys.path.insert(0, os.path.abspath(kit))
import build_vision as BV   # noqa: E402
import encoder as EN        # noqa: E402

vc = EN.config(mmproj)
assert vc["family"] == "inkling2v", vc["family"]
vcfg = {"mmproj": mmproj, "family": "inkling2v",
        "img_begin": "<|end_message|><|message_user|><|content_image|>",
        "img_end": "<|end_message|><|message_user|><|content_text|>",
        "end_states": "format"}
text = open(src).read()
out = BV.patch_control(text, True, vcfg, vc)
open(dst, "w").write(out)
print(f"control.loom: {len(text)} -> {len(out)} bytes; family {vc['family']}, patch {vc['patch']}, merge {vc['merge']}, "
      f"out_row {vc.get('out_row')}, E {vc['E']}")

<!--
Copyright 2026 bong-water-water-bong
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->
# Copyright 2026 1bit-MONSTER. Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file
# except in compliance with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

# LB27-LOOM: Loom cards for every Qwen3.8-27B GGUF on the board (cl-loomfun)

**What:** one card per bucket-1 board file, built on strixhalo ($WORK_DIR/cl-loomfun/lb27) from **header-only sparse
copies** of the pinned bytes. No weights are downloaded; the card binds the real file by sha256 in its lock.

**Tools:**
- `sparse_gguf.py REPO REV FILE OUT`: fetches the GGUF header by HTTP range and writes a sparse file of the true size.
  A card built from it is byte-identical to a real-file build (UD-Q4_K_XL, kit f7ad9e65; only llm_config's workdir
  path differs).
- `gguf_types.py`, `vocab_hash.py`: per-file tensor types; tokenizer equality.
- `build-all.sh`: the coverage pass. `build-full2.sh`, `build-tp.sh`, `build-bf16m.sh`, `migrate-ld.sh` build the
  baseline (A) cards: stock kit, text, MTP where present. `build-kb.sh` builds the B arm (kit-family).
- `mkmap.py`: cards-map.json for cl-lb (row id -> card, by exact sha256).

**Kit-family patches** (applied to a loom-skills origin/main checkout; local, unpublished):
- `patch_trail_probe.py` + `patch_tsuffix_probe.py` (chat_probe.py) and `patch_trail_build.py` (build.py): add
  `chat.system_trail` and `chat.tools_suffix_on`.
  - **system_trail:** a fixed text after the first system message whose lead line depends on thinking
    (Dirk-Qwen3.8's "terse" block).
  - **tools_suffix_on:** a tools block that closes differently with thinking on.
  - **Checks:** verify 42/42 on Dirk's template; the unsloth UD-Q4_K_XL, bartowski Q4_K_M and HauhauCS templates derive
    byte-identical chat blocks to the stock kit; `loom-opt --verify` rc 0 on the generated control.loom.
- **kb nodes:** `lb27-qwen38-27b-family{,-headrows,-o16}` carry the routed UD-Q4_K_XL card's settled choices to the
  same-geometry files.
  - Split by precondition: head_rows needs a Q6_K/BF16 head; gdn.o16 needs quantized GDN out weights.
  - UNVERIFIED per file until its #3158 gate + A/B.

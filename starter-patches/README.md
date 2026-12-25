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
<!--
-->
# Our changes to loom-skills' port starter

loom-fun/loom-skills (MIT, Jeremy Fowers + Daniel Holanda); pinned commit 618f89e1 (the one every package here was
built with). Each change is one `git format-patch` file against that commit, named `NNNN-<what>.patch`, with
the model and issue it is for. Upstream gaps are written up for the owner to pass on; no PRs to loom-fun ourselves.
- `0003-starter-vision-inkling2v-NumPy-reference-encoder.patch`: Inkling-2-Mini vision (projector `inkling2v`, ggml-org's mmproj); `ref_vit.py` branch from upstream llama.cpp 5c008e000's graph; first step of the Loom image path (~/briefs/INKLING-GGML-ORG-PLAN.md, V1). Runs on ggml-org's BF16 mmproj: 640 px -> (256, 2304), 480 px -> (144, 2304); not yet checked against llama-mtmd (needs the fork's inkling2v).
- `0004-starter-vision-inkling2v-encoder-plan.patch` (on top of 0003): the `inkling2v` family in `encoder.py` (config + plan), new generator pieces in `gen_vision.py` (`raster_cls` RoPE order: CLS (0, 0), patches 1-indexed; `cls_concat`; `col_scale` for ls1/ls2; `shuffle(order='spatial_outer', src_off=1)`), `T1`/`T1p` row scalars in `gen_component.py` / `test_encoder.py`. Builds from ggml-org's BF16 mmproj: 19 kernels, 632 launches; every new kernel passes `loom-opt` (hrx-loom 0.3.0) on ryzen. Not yet run on gfx1151 (kernel tests + whole-encoder cosine vs 0003's ref_vit need a box ticket).
- `0005-inkling2v-pad-not-resize.patch` (on 0004): inkling2v image preprocessing = upstream mtmd_image_preprocessor_inkling2v (llama.cpp 5c008e000): no resize unless the 40-aligned size exceeds 4096 tokens; `@vision_geometry` returns align_up(source); new device kernel `v_pad_canvas_hdr` copies the source top-left into a zero canvas (-1 after normalization); preprocess.py reference. CPU-checked over 40-4096 px; loom-opt parse + device test pending (box).
- `0006`-`0009` (on 0005, 27 Nov): vision test fixes found by the first gfx1151 run - test_encoder.py uses the inkling2v reference (it fell back to qwen_vl and needed a second patch-embed tensor); tests/run_tests.sh fails a test that crashed or printed no result (crashes passed silently); vk_common.py finds loom-test when VENV is the tools dir itself (an unpacked wheel's scripts/, not bin/ or Scripts/); tests/test_pad_hdr.py checks v_pad_canvas_hdr exactly (pad cases + a downscale case that must write nothing). Device run pending (box queue).

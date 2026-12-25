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
# cl-i679: loom-optimize-all (owner 2026-11-28) — Qwen3.5-4B (DFlash card), Qwen2.5-Coder 1.5B / 7B

Rooflines from loom-roofline `roofline.py` (Strix Halo preset, 228 GB/s, 43.8 TFLOP/s @ 85 W) on header-only stubs of the
pinned GGUFs (HF heads verified = the pinned oids): unsloth/Qwen3.5-4B-GGUF UD-Q4_K_XL (b252c561),
Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF Q4_K_M (cc324af0), Qwen/Qwen2.5-Coder-7B-Instruct-GGUF Q4_K_M (509287f7).
No llama.cpp baseline yet (box). Rerun with each card's llm_config.json (*.cfg.json): identical rows, so the GGUF metadata already had the layout. The DFlash drafted ceiling needs measured acceptance (roofline.py --draft-tune), from the box run.

| model | GB / decode token | decode ceiling | TARGET | stretch | prefill 1k ceiling @85 W | prefill TARGET | c4 TARGET |
|---|---|---|---|---|---|---|---|
| Qwen3.5-4B UD-Q4_K_XL | 2.901 (head 0.521) | 78.6 | 70.7 | 72.2 | 6079 | 2702 | 217.8 |
| Qwen2.5-Coder-1.5B Q4_K_M | 0.980 (head 0.191) | 232.6 | 189.4 | 189.4 | 16184 | 7194 | - |
| Qwen2.5-Coder-7B Q4_K_M | 4.371 (head 0.447) | 52.2 | 47.0 | 49.6 | 3305 | 1469 | - |

Next (box, cl-i679 lane runs, after Flint ticket B): llama.cpp ROCm baseline (pick_llamacpp.sh + perf.py --kind llama)
and the current card's Loom numbers (perf.py, from bench/ with roofline.json) per model -> eff + margin; decode
per-family profile from cl-220's board (tickets E/F, prof.py) instead of re-profiling. Then loom-optimize: decode first.

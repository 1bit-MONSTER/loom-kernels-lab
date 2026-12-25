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

# Inkling-2-Mini on the Loom route: native MXFP8 experts and an NVFP4 speed arm (engine#3333)

These tools build two variants of the loom-fun card
[`loom-fun/unsloth-Inkling-2-Mini-loom`](https://huggingface.co/loom-fun/unsloth-Inkling-2-Mini-loom) @ `a8354e77`:

- **A, as published.** Layers 20-23's routed experts are read as the checkpoint ships them: MXFP8 from
  `thinkingmachines/Inkling-2-Mini` @ `b85c3cfa`, file `model-00001-of-00001.safetensors`, sha256 `65e60f51…`. The card
  otherwise uses unsloth's Q8_0 re-quantization for them. The card's layers 0-19 already read the published NVFP4
  experts byte for byte.
- **B, speed.** A, plus the target model's attention matrices (q/k/v/rel/gate/output, 24 layers) and its output head
  re-quantized from the published BF16 to NVFP4.

No loom-fun code is copied here. The generators rewrite the pinned card's own programs at build time. The card's
programs are loom-fun's (Jeremy Fowers, Daniel Holanda; MIT); everything in this directory is ours and private
(this repository). Public issues carry results only (engine#3333).

## Measured (strixhalo, gfx1151, hrx-loom 0.2.0; numbers and commands on engine#3333)

| arm | decode @ 0.7k / 5.6k context | cold prefill, 5.6k prompt | mean KLD vs HF | same top-1 |
|---|---|---|---|---|
| stock card | 57.5 / 52.5 tok/s | 2,078 tok/s | 0.004571 | 98.02 % |
| A | 57.2 / 52.5 | 2,067 | 0.004583 | 97.99 % |
| B | 65.8 / 63.1 (+14 / +20 %) | 1,998 (−3.9 %) | 0.018259 | 95.07 % |

- **Speed:** `loom-serve`, preset 1 row × 32k with DSpark d=3, 2-3 interleaved rounds.
- **KLD:** llama-perplexity on weight-equivalent GGUFs (`eqv_tensors.py` + `gguf_swap.py`) against the shared HF reference
  (16 × 512 tokens, 4080 positions).

## Pieces

| file | what |
|---|---|
| `mxfp8_moe_v2.loom` | routed MXFP8 decode kernels (gate_up + SITU, down). Same launch and q8_1 input as the card's Q8_0 twins. E4M3 → f16 by shift-or, plus `vector.dot2f` |
| `gen_mxfp8_prefill.py` | MXFP8 prefill GEMMs, derived from the card's routed Q8_0 GEMMs. Staging is E4M3·2^(s−118) in f16, which is exact for this checkpoint's scales (113..118) |
| `conv_nvfp4_attn.py` | BF16 → NVFP4 converter for the attention matrices + head. Each blob is a 64-byte header (f32 global scale) followed by ggml `block_nvfp4` rows. The per-16 UE4M3 scale is the best of 3 by squared error. Every tensor gets a layout check against the card GGUF's Q8_0 |
| `gen_nvfp4_dense.py` | dense NVFP4 decode matvecs + head kernels, derived from the card's Q8_0 ones. The dot4 chains split at 16 values and the global scale is read from the header, so launch signatures are unchanged |
| `gen_nvfp4_gemm.py` | dense NVFP4 prefill GEMMs, derived from the card's `g_gemm_q8_0_store*`. Loads produce the Q8_0 path's own types: doubled signed E2M1 codes as int8, UE4M3·0.5 as f16 |
| `splice_armA.py`, `nosref.py`, `splice_armB.py` | card splices. The published safetensors becomes a second file of the `model` scope. `ONLY=attention\|head` builds the split arms |
| `eqv_tensors.py`, `gguf_swap.py`, `st_slice.py`, `tinfo_lib.py` | weight-equivalent GGUF arms for llama-perplexity, plus the streaming helpers |
| `tests/` | oracle tests: real checkpoint bytes, exact f64 references, mutation checks. They run `loom-run` on a GPU (gfx1201 or gfx1151), so CI does not run them. `loom-run-batch.sh` + `lrb-remote.sh` batch the device runs into one `box-hold` ticket |

## Traps found on the way

- **Placement in `llm.loom`.** Plain kernels with dynamic encoding layouts must come **before** every target-qualified
  kernel. Target-qualified kernels with encodings go next to the card's own GEMMs, and the rest go before the
  command defs. Get this wrong and you see `ENCODING/004` (naming SSA values of the *previous* kernel) at compile, or
  `source value %N has no target remap` at `loom-serve` registration.
- **A new parameter binding on `llm_advance`/`llm_verify` breaks the drafter stages** ("shared stages must implement the
  target bindings"). Add files to the existing `model` scope instead.
- **`loom-serve` returns `logprobs: null`.** Loom arms are compared by greedy agreement; KLD comes from the
  weight-equivalent GGUFs.

## Rebuild both cards

`build_cards.sh <loom-fun card@a8354e77 dir> <out dir>` rebuilds card A (default) and card B (opt-in) from repo files only, with
no GPU, in about a minute. Checked 23 Nov: the programs are code-identical to the cards handed to the #3158 gate (comments
only differ), and `model.json` and the lock are equal. The kernel inputs it uses:
- `mxfp8_moe_v2.loom`: the MXFP8 decode matvecs.
- `mxfp8_prefill5.loom`: the MXFP8 prefill GEMMs. This is `gen_mxfp8_prefill.py` output plus one hand edit (sref = 118
  inside each kernel); `nosref.py` drops the matching launch args.
- `codebook_free.py`: card B's NVFP4 GEMM decode by compare/select instead of a table lookup.

## Status

- **Device-free self-test:** `tests/selftest.py`. It checks the quantizer round trip, the E4M3/UE4M3 decoders, and the
  GEMMs' inlined UE4M3 for all 128 codes. With `CARD=<pinned loom-fun card dir>` it also runs the generators and their
  assertions; without it, exit 77 (skipped, not passed).
- **Paths:**
  - Test imports are repo-relative now.
  - Site paths are overridable: `INK_HF`, `INK_GGUF`, `INK_SLICE`, `INK_OUT`, `INK_BLOB`, `INK_GGUF_HEADER`, `WQ0_BF16`,
    `LOOM_RUN`. Their defaults are the lane's current locations (ryzen `~/tmp-cl-nvfp4`, strixhalo `$WORK_DIR/cl-nvfp4`,
    `$WORK_DIR/cl-inkling`).
- **Device tests:** still driven by `tests/loom-run-batch.sh` + `lrb-remote.sh`. Moving them onto `tools/sh-hold` is
  a follow-up.

## vision_embed.py (cl-loomfun, 27 Nov) - Inkling vision, dispatch side
Rewrites an r8-layout card's `llm.loom` so `@g_embed` takes image rows (the loom-skills kit's VISION form; image rows skip
token_embd_norm as upstream inkling2.cpp). Apache-2.0 on purpose: per the owner's open-licence rule the vision card and its
generator patches publish openly; this file holds no private kernel. Checked on the published card's llm.loom
(sha 70d69cf5): loom-opt canonicalize rc 0; source-low gives the same 18 distinct / 2,280 errors as the unmodified file
(template facts that only serving supplies). Device check pending (vision gate).

## vision_control.py (cl-loomfun, 27 Nov) - Inkling vision, chat side
Applies the kit's build_vision.patch_control (kit branch cl-loomfun/inkling2v: inkling2v family + pad-not-resize geometry)
to an r8-layout card's control.loom: custom chat, end_states "format", image markers as upstream mtmd
(`<|end_message|><|message_user|><|content_image|>` ... `<|end_message|><|message_user|><|content_text|>`). On the published
card's control.loom: 232,520 -> 254,946 bytes, loom-opt canonicalize rc 0 (same as the unmodified file). Apache-2.0 (publishes
with the vision card).

## assemble_vision_card.py (cl-loomfun, 27 Nov) - the vision card, offline
Copies the published text card, applies vision_embed.py + vision_control.py, adds the kit's image component
(build_vision.write_component: vision_{encoder,prepare,stages,control}.loom), and binds the projector from the card's own
checkpoint origin: unsloth/Inkling-2-Mini-GGUF @ 8078d149 `mmproj-BF16.gguf` (Apache-2.0; 641,805,760 B, sha 2c165c78...),
added to model.json.lock. Built on strixhalo as $WORK_DIR/cl-loomfun/vision-card/card-v1: every program canonicalizes
(vision_encoder.loom with the kit's dual_target header, as it links with llm.loom's target declarations). Device smoke +
vision gate pending.
- 27 Nov: **card-v2** = the same three generators applied to the shipped native card (1bit-MONSTER/Inkling-2-Mini-NVFP4-MXFP8-loom @ 82bf45eb, #3553): vision_embed applies cleanly to its llm.loom (b0e08569), control.loom is identical to afcb64b0's; every program canonicalizes. The device smoke (queue-1127f) now compares the native text card with card-v2.

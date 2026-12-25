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

# Qwen3.8-Flash-Next UD-IQ3_XXS on the Loom route (engine#679)

The target is the loom-fun card [`loom-fun/unsloth-Qwen3.8-Flash-Next-loom`](https://huggingface.co/loom-fun/unsloth-Qwen3.8-Flash-Next-loom)
@ `d847c21b` (MIT, hrx-loom 0.2.0), re-targeted from unsloth's UD-Q4_K_XL (111 GB, too big for the box's >= 16 GB-free
rule) to **UD-IQ3_XXS** (83.6 GB). That is the file engine#679 measures. The bar is 31.15 tok/s decode at 18.8k context.

As in `inkling2/`, no loom-fun code is copied: generators here rewrite the pinned card's programs at build time.

## What the re-target needs (header censuses of both files)

| role | card's file (UD-Q4_K_XL) | ours (UD-IQ3_XXS) |
|---|---|---|
| dense: attention, ssm_out, shared-expert gate/up, head, token_embd | Q8_0 | **Q6_K** |
| routed gate/up | Q4_K, Q5_K | **IQ2_S** (26 layers), **IQ3_XXS** (21), **IQ4_XS** (1) |
| routed down | Q5_1, Q8_0 | **IQ4_NL** (45), **Q2_0** (3) |
| shared-expert down, hyper-connections, PLE key/value | Q8_0 | Q8_0 |

- **Dense Q6_K: read natively at decode.** Dense weights dominate this model's decode bytes: ~2.84 GB of Q6_K per token
  (attn_qkv 774 MB, attn_gate 464, ssm_out 464, full-attention q/k/v/o ~490, shared experts ~126, head 521), against
  ~0.9 GB of active routed experts. A lossless repack into int8 codes plus two f32 scales per 32 (`d * sc_j` is exact
  in f32, and `d * sc_j * (q - 32)` needs at most 24 bits) costs 40 B per 32 values against Q6_K's 26.25: **1.52x**,
  about +1.4 GB or ~6.7 ms per token at ~210 GB/s. So decode reads Q6_K through a native format module plus dot
  twins of the card's `kernel/q8.loom`: the same 32 bf16 codes, with two f32 scales. The repack remains an option for
  the compute-bound prefill GEMMs, and `q6k_repack.py` is the oracle for the native decoder.
- **Routed experts:** native-format kernels. An int8 repack would roughly triple the expert bytes, and decode is
  bandwidth-bound.

## Files

| file | what |
|---|---|
| `gguf_locate.py` | stdlib: name -> type, dims, absolute offset, byte count, from a split's header (for `dd` cuts on the box) |
| `q6k_repack.py` | the Q6_K repack + its proof. Measured: `blk.0.attn_qkv` 10240 x 2560, **0 of 26,214,400 values differ bit-wise** from gguf-py's reference dequantizer |
| `q6_k.loom` | native Q6_K: `fn_q6_k_load_chunk32` (codes + two f32 half scales per 32), `fn_q6_k_batch_partial` (the twin of the card's batched Q8 dot), test kernel `fn_q6_k_test_linear` |
| `lift_corpus.py`, `gen/kquant_lanes.loom` | lifts named functions + callees out of our fork's Loom corpus (`kquant_decode_f32.loom`, ours, Apache-2.0) at a recorded commit; today: the IQ3_XXS and IQ2_S grid fills + lane parts |
| `experts_iq.loom` | routed gate/up rows in IQ3_XXS / IQ2_S in the card's expert shape (16 lanes per 256-block, two blocks per wave32 step, grid in workgroup memory), test kernel `fn_iq_test_expert_gate_up` |
| `tests/test_iq_experts.py` | the expert rows on 16 real experts vs gguf-py's dequantize |
| `experts_down.loom` | routed down rows in IQ4_NL / Q2_0 (width 640: per-lane 32-value chunks), test kernel `fn_down_test_expert` |
| `tests/test_down_experts.py` | the down rows on 16 real experts vs gguf-py's dequantize, with a wrong-routing control |
| `tests/test_q6k_linear.py` | the Q6_K linear on real tensors vs the exact oracle; record/replay through `inkling2/tests/loom-run-batch.sh` + `lrb-remote.sh` |

## Measured

- **Q6_K linear, strixhalo gfx1151, hrx-loom 0.3.0** (one `box-hold gpu` ticket, 23 Nov), real tensors from our split 2.
  Error is max|d| / max|ref| against bf16 activations x the exact decode, in f64:

  | tensor | tokens | error |
  |---|---|---|
  | `blk.0.attn_qkv` 10240 x 2560 | 5 | **9.28e-08** |
  | `blk.0.attn_qkv` 10240 x 2560 | 1 | **9.94e-08** |
  | `blk.0.ffn_gate_shexp` 640 x 2560 | 4 | **8.77e-08** |

  Negative control, the same device output against deliberately wrong decodes: swapped half scales 1.33, no -32 bias 0.975.
  So the test discriminates.
- **Routed gate/up, IQ2_S and IQ3_XXS**, strixhalo gfx1151, hrx-loom 0.3.0 (one ticket, 23 Nov). 16 real experts
  (blk.0 IQ2_S, blk.14 IQ3_XXS), 3 tokens x 10 router slots, card launch shape (160, tokens, slots) x 128.
  Error vs gguf-py dequantize x bf16 activations in f64:

  | format | gate | up |
  |---|---|---|
  | IQ2_S | **8.15e-08** | **1.16e-07** |
  | IQ3_XXS | **9.18e-08** | **9.12e-08** |

  Negative control, the same output against an oracle with every slot's expert shifted by one: 1.28 / 1.16.
- **Routed down, IQ4_NL and Q2_0**, same ticket form: 16 real experts (blk.0 IQ4_NL, blk.8 Q2_0), 3 x 10 slots, input
  [tokens, slots, 640] bf16. IQ4_NL **7.47e-08**, Q2_0 **1.03e-07**; wrong-routing control 1.24 / 1.44.

Format coverage of the file's routed experts is now complete except the single IQ4_XS gate/up layer: gate/up IQ2_S +
IQ3_XXS (47 of 48 layers), down IQ4_NL + Q2_0 (48 of 48). Dense Q6_K is done (decode shape).

## The splice (next): what the card needs per format

`program/dispatch/experts.loom` picks each layer's format with **hard-coded layer-index tests**: layer 2 is Q5_K;
layers 4, 30 and >= 46 have Q8_0 down; layer 48, the MTP layer, has Q8_0 gate/up. Each format has three paths:

| path | kernel | when | ours |
|---|---|---|---|
| direct | `expert_gate_up_<fmt>`, `expert_down_<fmt>` | a few tokens (decode / verify) | **done**: `experts_iq.loom` (IQ2_S, IQ3_XXS), `experts_down.loom` (IQ4_NL, Q2_0, IQ4_XS) |
| bucketed | `expert_bucket_gate_up_<fmt>`, `expert_bucket_down_<fmt>` | medium token counts (tasks by expert) | to write: same decode, the card's task records |
| matrix | `expert_matrix(contraction, format, rows, ...)` | prefill | to write: per-format staging in the card's GEMM |

So the splice generator will:
1. **Rewrite the layer -> format map** from our file's headers (`gguf_locate.py`): gate/up IQ2_S / IQ3_XXS / IQ4_XS,
   down IQ4_NL / Q2_0. The MTP layer keeps the card's Q8_0 path, since its experts come from the separate Q8_0 drafter.
2. **Add the three paths per new format**, and Q6_K at every dense call site (`@flash_next.project_dense_q8`, head,
   draft vocab, hyper-connections, MTP, embedding lookup) plus the GDN weights policy (`weights.loom` assumes Q8 sizes).
3. **Bring up on the box:** registration, short goldens, then the loom-benchmark gates and the #3158 accuracy row.
- **IQ4_XS gate/up (direct)**, blk.47, 16 real experts: gate **7.62e-08**, up **1.08e-07** (wrong-routing control
  1.56 / 1.09). Re-run after the shared IQ4 refactor: IQ4_NL 7.47e-08 and Q2_0 1.03e-07, the same values as before.
- **Bucketed path, every routed format** (the card's route-record table: 4 tokens x 10 slots over 16 real experts, 16
  records, a fixed 37-worker set over (task, feature)): IQ2_S gate/up 1.31e-07 / 1.02e-07, IQ3_XXS 1.31e-07 / 8.19e-08,
  IQ4_XS 8.19e-08, IQ4_NL down 8.97e-08, Q2_0 down 1.15e-07.
  - Label slip: the IQ4_XS "up" row reuses the gate tensor, and the down rows print as "gate".
- `tests/lrb-replay-remap.sh` replays runs recorded from another checkout path. The record key hashes absolute paths.

## Dense call sites the splice must re-point to Q6_K (from the pinned card's command programs)

| program | tensor | card's binding | ours |
|---|---|---|---|
| `dispatch/projection.loom`, `dispatch/gdn_fusion.loom` | `attn_qkv`, `attn_gate`, `ssm_out` (GDN layers) | Q8_0 views; `weights.loom` prepares them into channel4 planes | Q6_K: the `@prepare_weight` policy must skip them (the planes assume 34-byte blocks); decode through `fn_q6_k_batch_partial` |
| `qsa_attention.loom` | `attn_q`, `attn_k`, `attn_v`, `attn_output` (QSA layers) | Q8_0 views | Q6_K |
| `dispatch/experts.loom` | `ffn_gate_shexp`, `ffn_up_shexp` | Q8_0 | Q6_K (`ffn_down_shexp` stays Q8_0) |
| `head.loom` | `output.weight` | `view<675430400xi8>` (Q8_0 size) | Q6_K, 521,472,000 bytes |
| `dispatch/embedding.loom`, `epoch.loom`, `mtp.loom` | `token_embd.weight` | `view<675430400xi8>` | Q6_K row decode for the lookup |
| unchanged | `hc_*`, `ple_key`/`ple_value`, `ffn_down_shexp`, MTP `eh_proj` | Q8_0 | Q8_0 (same in our file) |

Layer 2's `attn_qkv` / `attn_gate` / shared gate/up are Q8_0 in our file, so they keep the card's path.

**Bring-up order.** First, every new format at every token count goes through the proven decode-shaped kernels: direct,
bucketed, and the Q6_K batch partial. That is correct but slow at prefill. The splice can then be gated for accuracy
(#3158) before any GEMM work. After that come the prefill GEMMs: `expert_matrix` per expert format, and the Q6_K
twins of `kernel/q8_projection.loom` / `q8_0_bf16_matrix`.

## Prefill: the card's expert GEMM needs one decoder per format

The first form is correct at every token count but cannot prefill long prompts. The direct expert path reads one
expert row per (token, slot) with no reuse across tokens: an 18.8k-token prompt reads about 18.8k x 0.9 GB of expert
weights, roughly 17 TB. The dense Q6_K linear adds about 6.7 TB at 8-token panels. The #679 bar needs that prefill, so
the GEMMs come next.

The card's expert GEMM (`kernel/expert_matrix.loom`, used at >= 256 tokens through route records of 128) is format-
agnostic except one function: `@expert_affine_coefficients(down, q8, q5, weight, row_origin, block32, half) ->
(16 x bf16 codes, f32 scale, f32 bias)`, with value = scale * code + bias, called per 16-value half of a 32-value block.
So each of our formats needs a `chunk16` decoder; all of them have bias 0:

| format | codes for one half | scale | grid |
|---|---|---|---|
| IQ4_NL | 16 nibbles -> codebook (int8) | d | - |
| IQ4_XS | the same, sub-block block32 % 8 | d * (ls - 32) | - |
| Q2_0 | 4 bytes of 2-bit codes -> -1..2 | d | - |
| IQ3_XXS | 4 grid entries x signs (+-4..62) | d * (0.5 + s) * 0.5 | 1 KiB, workgroup memory |
| IQ2_S | 2 grid entries x signs ({8, 25, 43}) | d * (0.5 + s) * 0.25, per 16 values | 4 KiB, workgroup memory |

The grid formats also need the tile kernel to fill a grid at kernel start (an edit to the card's tile template), so
the non-grid formats go first. The dense side is the same idea for the card's `q8_matrix` (Q6_K: 16 codes q - 32 plus
the half's own `d * sc` scale).
- **Prefill decoders, per value, 64 real rows each** (strixhalo gfx1151, hrx-loom 0.3.0, run 24 Nov): IQ4_NL, Q2_0,
  IQ4_XS, IQ2_S and IQ3_XXS all equal gguf-py's dequantize **bit for bit**. Q2_0's zeros carry +0.0 where gguf-py has
  -0.0 (0 x negative d), which is the same value. After the shared-scale refactor, the IQ4_XS decode re-runs unchanged
  (7.62e-08 / 1.08e-07).

### The expert GEMM edit (splice edit 11, design)

Read off the pinned card's `kernel/expert_matrix.loom`:
- **Two GEMM shapes.** Route records of 64 rows go through the `@flash_next.expert_tile` template, which decodes with
  `@expert_affine_coefficients`. Records of 128 rows go through separate kernels (`expert_block_gate`,
  `expert_down_stream`) with their own decode. Our layers use **64-row records** at >= 256 tokens, so one template and
  one decode function cover them.
- **One scale per 32-value block.** The tile stores one (scale, bias) per row per K32 block: only the half-0 packet
  writes metadata. It multiplies that block's dot, computed as two chained 16-deep WMMAs, by that one scale.
- **IQ2_S (26 of 48 layers) and the dense Q6_K have a scale per 16 values.** Folding the ratio into the codes is not
  exact: (2s + 1) x grid reaches 1,333, which needs 11 bits, and bf16 has 8.

The edit:
1. **Format index:** `%fn_format: index` threads through the template (0 = the card's own formats; ours = 10 IQ2_S,
   11 IQ3_XXS, 12 IQ4_XS, 13 IQ4_NL, 14 Q2_0), and `@expert_affine_coefficients` branches to our chunk16 decoders on it.
2. **Row stride per format:** 820 / 980 / 1360 bytes (gate/up, K 2560) and 360 / 180 (down, K 640).
3. **Bias off for ours:** `has_bias` is false for our formats (bias 0), which skips the row sums.
4. **Per-16 scale:** metadata goes from 2 to 3 f32 per column; the half-1 packet stores the second scale. For per-16
   formats the two WMMAs stay separate and get `mma0 * s0 + mma1 * s1 + acc`. Per-32 formats keep the card's chained
   path, since the flag is compile-time.
5. **Grid formats:** the grid is allocated and filled at template start, before any packet work, by all threads.
6. **Schedules and dispatch:** new 64-row `@flash_next.expert_schedule` specializations for our format codes; the
   dispatch launches `@expert_matrix` with our code at >= 256 tokens. Our layers' records are 64 rows.

The middle range, 5-255 tokens, stays on the direct kernels for now (correct, slower).


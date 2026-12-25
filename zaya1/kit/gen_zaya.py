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
"""ZAYA1 (arch `zaya`) kernels for the loom-port-llm starter (engine#3322, cl-loom). Reference: ../zaya_oracle.py.

Every ZAYA layer runs GQA attention (the starter's KV store, flash/decode attention) AND keeps per-sequence state in
the runtime's recurrent slots (gen_gdn.SLOT protocol, as reference/lfm2moe-example's short conv does):
  slot layer region = [2][NQK] f32 raw q|k rows (the CCA conv history, older first) + [H] f32 previous normed input.
Kernels (all f32, correctness first):
  g_zaya_in_scale   x = (x + b) * w; h = rmsnorm(x) * attn_norm.0                       (after g_embed)
  g_zaya_prev_h     hp[t] = h[t-1] in the span, the slot's stored row for the span's first token (0 when fresh)
  g_zaya_cca        depthwise 2-tap + grouped 2-tap conv over [history | span] q|k, q/k mix, per-head rms (1e-24),
                    k_scale -> qo, ko; packs v = [v1 | v2]
  g_zaya_commit     publish the span's last 2 raw q|k rows and its last h row (after every reader of the slot)
  g_zaya_res_norm   x = (y + ab) * aw + (x + rb) * rw; h = rmsnorm(x) * nw                (both residual combines)
  g_zaya_r_mix[0]   r += b (+ eda * rprev); rprev <- r; z = rmsnorm(r) * ffn_norm          (router input; [0]: layer 0)
  g_zaya_bias_gelu  z = gelu_tanh(z + b)
  g_zaya_pick       softmax over 17, e = argmax(p[:16] + bias[:16]), keep = p[e]+bias[e] > p[16]+bias[16];
                    ids[t] = e, wts[t] = keep ? p[e] : 0                                    (the starter's experts follow)
"""
import os

from gen_gdn import SLOT


def geometry(cfg):
    z = cfg["zaya"]
    H, NH, NKV, D = cfg["hidden"], cfg["heads"], cfg["kv_heads"], cfg["head_dim"]
    NQ, NK = NH * D, NKV * D
    NQK = NQ + NK
    LB = ((2 * NQK + H) * 4 + 255) // 256 * 256
    return dict(H=H, NH=NH, NKV=NKV, D=D, NQ=NQ, NK=NK, NQK=NQK, NG=NH + NKV, GQA=NH // NKV, RH=z["router_hidden"],
                NE=z["experts"], LB=LB, slot_bytes=LB * cfg["layers"], eps=cfg["rms_eps"])


def _rows(H, lanes=256):
    assert H % lanes == 0
    return H // lanes


def _span_prelude(NL, indent="  "):
    return f"""{indent}%span_bound = scalar.assume %span32 [range(%span32, 0, 8191)] : i32
{indent}%span = index.cast %span_bound : i32 to index
{indent}%active, %length, %start32, %row, %first = func.call @g_gdn_span(%metadata, %spans, %span) : (buffer, index, index) -> (i1, index, i32, index, index)
{indent}%layer_bytes = index.scale %layer, %layer_stride : index, offset -> offset
{indent}%reader, %writer, %fresh = func.call @g_gdn_slots(%origins, %row, %start32, %layer_bytes) : (buffer, index, i32, offset) -> (offset, offset, i1)
{indent}%rel_value = index.sub %token, %first : index
{indent}%rel = index.assume %rel_value [range(%rel_value, 0, 8191)] : index
"""


def in_scale(G):
    H, R = G["H"], _rows(G["H"])
    return f"""
// x = (x + b) * w (ZAYA input_hidden_states_scale), then h = rmsnorm(x) * w_norm (layer 0's attn_norm)
kernel.def export("g_zaya_in_scale") @g_zaya_in_scale(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %x: buffer, %b: buffer, %w: buffer, %wn: buffer, %h: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %cR = index.constant {R} : index
  %c256 = index.constant 256 : index
  %zero_f = scalar.constant 0.0 : f32
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{H}xf32>
  %h_view = buffer.view %h[%zero] : buffer -> view<[%tokens]x{H}xf32>
  %b_view = buffer.view %b[%zero] : buffer -> view<{H}xf32>
  %w_view = buffer.view %w[%zero] : buffer -> view<{H}xf32>
  %n_view = buffer.view %wn[%zero] : buffer -> view<{H}xf32>
  %ss = scf.for %r = [%c0 to %cR step %c1](%a = %zero_f : f32) -> (f32) {{
    %base = index.mul %r, %c256 : index
    %ci = index.add %base, %lane : index
    %c = index.assume %ci [range(%ci, 0, {H - 1})] : index
    %xv = view.load %x_view[%token, %c] : view<[%tokens]x{H}xf32> -> f32
    %bv = view.load %b_view[%c] : view<{H}xf32> -> f32
    %wv = view.load %w_view[%c] : view<{H}xf32> -> f32
    %xb = scalar.addf %xv, %bv : f32
    %xs = scalar.mulf %xb, %wv : f32
    view.store %xs, %x_view[%token, %c] : f32, view<[%tokens]x{H}xf32>
    %a2 = scalar.fmaf %xs, %xs, %a : f32
    scf.yield %a2 : f32
  }}
  %sum = kernel.workgroup.reduce<addf> %ss : f32
  %count = scalar.constant {float(H)} : f32
  %eps = scalar.constant {G["eps"]} : f32
  %mean = scalar.divf %sum, %count : f32
  %stable = scalar.addf %mean, %eps : f32
  %inv = scalar.rsqrtf %stable : f32
  scf.for %r2 = [%c0 to %cR step %c1] {{
    %base2 = index.mul %r2, %c256 : index
    %ci2 = index.add %base2, %lane : index
    %c2 = index.assume %ci2 [range(%ci2, 0, {H - 1})] : index
    %x2 = view.load %x_view[%token, %c2] : view<[%tokens]x{H}xf32> -> f32
    %nw = view.load %n_view[%c2] : view<{H}xf32> -> f32
    %xn = scalar.mulf %x2, %inv : f32
    %hv = scalar.mulf %xn, %nw : f32
    view.store %hv, %h_view[%token, %c2] : f32, view<[%tokens]x{H}xf32>
  }}
  kernel.return
}}
"""


def res_norm(G):
    H, R = G["H"], _rows(G["H"])
    return f"""
// ZAYA learned residual combine: x = (y + ab) * aw + (x + rb) * rw; h = rmsnorm(x) * nw
kernel.def export("g_zaya_res_norm") @g_zaya_res_norm(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %y: buffer, %ab: buffer, %aw: buffer, %x: buffer, %rb: buffer, %rw: buffer, %wn: buffer, %h: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %cR = index.constant {R} : index
  %c256 = index.constant 256 : index
  %zero_f = scalar.constant 0.0 : f32
  %y_view = buffer.view %y[%zero] : buffer -> view<[%tokens]x{H}xf32>
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{H}xf32>
  %h_view = buffer.view %h[%zero] : buffer -> view<[%tokens]x{H}xf32>
  %ab_view = buffer.view %ab[%zero] : buffer -> view<{H}xf32>
  %aw_view = buffer.view %aw[%zero] : buffer -> view<{H}xf32>
  %rb_view = buffer.view %rb[%zero] : buffer -> view<{H}xf32>
  %rw_view = buffer.view %rw[%zero] : buffer -> view<{H}xf32>
  %n_view = buffer.view %wn[%zero] : buffer -> view<{H}xf32>
  %ss = scf.for %r = [%c0 to %cR step %c1](%a = %zero_f : f32) -> (f32) {{
    %base = index.mul %r, %c256 : index
    %ci = index.add %base, %lane : index
    %c = index.assume %ci [range(%ci, 0, {H - 1})] : index
    %yv = view.load %y_view[%token, %c] : view<[%tokens]x{H}xf32> -> f32
    %xv = view.load %x_view[%token, %c] : view<[%tokens]x{H}xf32> -> f32
    %abv = view.load %ab_view[%c] : view<{H}xf32> -> f32
    %awv = view.load %aw_view[%c] : view<{H}xf32> -> f32
    %rbv = view.load %rb_view[%c] : view<{H}xf32> -> f32
    %rwv = view.load %rw_view[%c] : view<{H}xf32> -> f32
    %ya = scalar.addf %yv, %abv : f32
    %xr = scalar.addf %xv, %rbv : f32
    %xw = scalar.mulf %xr, %rwv : f32
    %v = scalar.fmaf %ya, %awv, %xw : f32
    view.store %v, %x_view[%token, %c] : f32, view<[%tokens]x{H}xf32>
    %a2 = scalar.fmaf %v, %v, %a : f32
    scf.yield %a2 : f32
  }}
  %sum = kernel.workgroup.reduce<addf> %ss : f32
  %count = scalar.constant {float(H)} : f32
  %eps = scalar.constant {G["eps"]} : f32
  %mean = scalar.divf %sum, %count : f32
  %stable = scalar.addf %mean, %eps : f32
  %inv = scalar.rsqrtf %stable : f32
  scf.for %r2 = [%c0 to %cR step %c1] {{
    %base2 = index.mul %r2, %c256 : index
    %ci2 = index.add %base2, %lane : index
    %c2 = index.assume %ci2 [range(%ci2, 0, {H - 1})] : index
    %x2 = view.load %x_view[%token, %c2] : view<[%tokens]x{H}xf32> -> f32
    %nw = view.load %n_view[%c2] : view<{H}xf32> -> f32
    %xn = scalar.mulf %x2, %inv : f32
    %hv = scalar.mulf %xn, %nw : f32
    view.store %hv, %h_view[%token, %c2] : f32, view<[%tokens]x{H}xf32>
  }}
  kernel.return
}}
"""


def prev_h(G):
    H, NQK, LB, NL = G["H"], G["NQK"], G["LB"], G["slot_bytes"] // G["LB"]
    HB = H // 256
    SL = LB // 4
    return f"""
// hp[t] = h[t - 1] inside the span; the span's first token takes the slot's stored row (zeros at position 0)
kernel.def export("g_zaya_prev_h") @g_zaya_prev_h(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %hb = index.constant {HB} : index
  kernel.launch.config workgroups(%tokens, %hb, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %spans_arg: index, %layer_arg: index, %metadata: buffer, %info: buffer, %origins: buffer, %arena: buffer, %h: buffer, %hp: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, {NL - 1})] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %thread_id = kernel.workitem.id<x> : index
  %thread = index.assume %thread_id [range(%thread_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0_i32 = scalar.constant 0 : i32
  %zero_f = scalar.constant 0.0 : f32
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %layer_stride = index.constant {LB} : offset
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %h_view = buffer.view %h[%zero] : buffer -> view<[%tokens]x{H}xf32>
  %hp_view = buffer.view %hp[%zero] : buffer -> view<[%tokens]x{H}xf32>
  %live32 = view.load %info_view[%token, 2] : view<[%tokens]x4xi32> -> i32
  %span32 = view.load %info_view[%token, 3] : view<[%tokens]x4xi32> -> i32
  %live = scalar.cmpi ne, %live32, %c0_i32 : i32
  %blk = kernel.workgroup.id<y> : index
  %blk_off = index.mul %blk, %c256 : index
  %c_raw = index.add %thread, %blk_off : index
  %ch = index.assume %c_raw [range(%c_raw, 0, {H - 1})] : index
  %val = scf.if %live -> (f32) {{
{_span_prelude(NL, "    ")}    %inside = index.cmp ugt, %rel, %c0 : index
    %v = scf.if %inside -> (f32) {{
      %pt = index.sub %token, %c1 : index
      %ptb = index.assume %pt [lt(%pt, %tokens)] : index
      %hv = view.load %h_view[%ptb, %ch] : view<[%tokens]x{H}xf32> -> f32
      scf.yield %hv : f32
    }} else {{
      %sv = scf.if %fresh -> (f32) {{
        scf.yield %zero_f : f32
      }} else {{
        %slot_view = buffer.view %arena[%reader] : buffer -> view<{SL}xf32>
        %off = index.constant {2 * NQK} : index
        %si = index.add %off, %ch : index
        %sib = index.assume %si [range(%si, {2 * NQK}, {2 * NQK + H - 1})] : index
        %s = view.load %slot_view[%sib] : view<{SL}xf32> -> f32
        scf.yield %s : f32
      }}
      scf.yield %sv : f32
    }}
    scf.yield %v : f32
  }} else {{
    scf.yield %zero_f : f32
  }}
  view.store %val, %hp_view[%token, %ch] : f32, view<[%tokens]x{H}xf32>
  kernel.return
}}
"""


def cca(G):
    NQ, NK, NQK, D, NH, NKV, GQA, NG, LB = G["NQ"], G["NK"], G["NQK"], G["D"], G["NH"], G["NKV"], G["GQA"], G["NG"], G["LB"]
    NL, SL = G["slot_bytes"] // LB, LB // 4
    assert NQK // NG == D, "ZAYA: conv groups = heads (icg = head_dim)"
    V1 = NK // 2

    def raw(tag, tok, c, ind):
        """raw q|k value at token `tok`, channel `c` (q for c < NQ, else k)."""
        return f"""{ind}%isq_{tag} = index.cmp ult, {c}, %cNQ : index
{ind}%raw_{tag} = scf.if %isq_{tag} -> (f32) {{
{ind}  %cq_{tag} = index.assume {c} [range({c}, 0, {NQ - 1})] : index
{ind}  %vq_{tag} = view.load %q_view[{tok}, %cq_{tag}] : view<[%tokens]x{NQ}xf32> -> f32
{ind}  scf.yield %vq_{tag} : f32
{ind}}} else {{
{ind}  %ck0_{tag} = index.sub {c}, %cNQ : index
{ind}  %ck_{tag} = index.assume %ck0_{tag} [range(%ck0_{tag}, 0, {NK - 1})] : index
{ind}  %vk_{tag} = view.load %k_view[{tok}, %ck_{tag}] : view<[%tokens]x{NK}xf32> -> f32
{ind}  scf.yield %vk_{tag} : f32
{ind}}}
"""

    def back(tag, b, ind):
        """value `b` tokens back from %token at channel %c (history row when it falls before the span)."""
        hist_row = "%rel" if b == 2 else "%c1"
        return f"""{ind}%bk_{tag} = index.constant {b} : index
{ind}%in_{tag} = index.cmp uge, %rel, %bk_{tag} : index
{ind}%x_{tag} = scf.if %in_{tag} -> (f32) {{
{ind}  %ts0_{tag} = index.sub %token, %bk_{tag} : index
{ind}  %ts_{tag} = index.assume %ts0_{tag} [lt(%ts0_{tag}, %tokens)] : index
{raw(tag, f"%ts_{tag}", "%c", ind + "  ")}{ind}  scf.yield %raw_{tag} : f32
{ind}}} else {{
{ind}  %hx_{tag} = scf.if %fresh -> (f32) {{
{ind}    scf.yield %zero_f : f32
{ind}  }} else {{
{ind}    %hr0_{tag} = index.mul {hist_row}, %cNQK : index
{ind}    %hr1_{tag} = index.add %hr0_{tag}, %c : index
{ind}    %hr_{tag} = index.assume %hr1_{tag} [range(%hr1_{tag}, 0, {2 * NQK - 1})] : index
{ind}    %hv_{tag} = view.load %slot_view[%hr_{tag}] : view<{SL}xf32> -> f32
{ind}    scf.yield %hv_{tag} : f32
{ind}  }}
{ind}  scf.yield %hx_{tag} : f32
{ind}}}
"""

    return f"""
// ZAYA CCA front for one (token, head-group): conv over [slot history | span] raw q|k, mix, per-head rms, k_scale.
// Workgroup (token, g), lane o = channel g*{D} + o. Groups 0..1 also pack v = [v1 | v2] (v1, v2: {V1} wide each).
kernel.def export("g_zaya_cca") @g_zaya_cca(%tokens: index) {{
  %c1 = index.constant 1 : index
  %cD = index.constant {D} : index
  %cG = index.constant {NG} : index
  kernel.launch.config workgroups(%tokens, %cG, %c1) workgroup_size(%cD, %c1, %c1) : index
}} launch(%tokens_arg: index, %spans_arg: index, %layer_arg: index, %metadata: buffer, %info: buffer, %origins: buffer, %arena: buffer, %q: buffer, %k: buffer, %v1: buffer, %v2: buffer, %dw: buffer, %dwb: buffer, %grp: buffer, %grpb: buffer, %ks: buffer, %qo: buffer, %ko: buffer, %v: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, {NL - 1})] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %g_id = kernel.workgroup.id<y> : index
  %g = index.assume %g_id [range(%g_id, 0, {NG - 1})] : index
  %o_id = kernel.workitem.id<x> : index
  %o = index.assume %o_id [range(%o_id, 0, {D - 1})] : index
  %zero = index.constant 0 : offset
  %c0_i32 = scalar.constant 0 : i32
  %zero_f = scalar.constant 0.0 : f32
  %half = scalar.constant 0.5 : f32
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %cD = index.constant {D} : index
  %cNQ = index.constant {NQ} : index
  %cNQK = index.constant {NQK} : index
  %cNH = index.constant {NH} : index
  %cGQA = index.constant {GQA} : index
  %layer_stride = index.constant {LB} : offset
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %q_view = buffer.view %q[%zero] : buffer -> view<[%tokens]x{NQ}xf32>
  %k_view = buffer.view %k[%zero] : buffer -> view<[%tokens]x{NK}xf32>
  %dw_view = buffer.view %dw[%zero] : buffer -> view<{2 * NQK}xf32>
  %dwb_view = buffer.view %dwb[%zero] : buffer -> view<{NQK}xf32>
  %grp_view = buffer.view %grp[%zero] : buffer -> view<{2 * NQK * D}xf16>
  %grpb_view = buffer.view %grpb[%zero] : buffer -> view<{NQK}xf32>
  %ks_view = buffer.view %ks[%zero] : buffer -> view<{NKV}xf32>
  %live32 = view.load %info_view[%token, 2] : view<[%tokens]x4xi32> -> i32
  %span32 = view.load %info_view[%token, 3] : view<[%tokens]x4xi32> -> i32
  %live = scalar.cmpi ne, %live32, %c0_i32 : i32
  %gbase = index.mul %g, %cD : index
  %ch0 = index.add %gbase, %o : index
  %ch = index.assume %ch0 [range(%ch0, 0, {NQK - 1})] : index
  %is_q = index.cmp ult, %g, %cNH : index
  %m = scf.if %live -> (f32) {{
{_span_prelude(NL, "    ")}    %slot_view = buffer.view %arena[%reader] : buffer -> view<{SL}xf32>
    %bias_o = view.load %grpb_view[%ch] : view<{NQK}xf32> -> f32
    %row0 = index.mul %ch, %cD : index
    %acc = scf.for %i = [%c0 to %cD step %c1](%a = %bias_o : f32) -> (f32) {{
      %ci = index.add %gbase, %i : index
      %c = index.assume %ci [range(%ci, 0, {NQK - 1})] : index
{back("b2", 2, "      ")}{back("b1", 1, "      ")}{raw("b0", "%token", "%c", "      ")}      %wa0 = index.mul %c, %c2 : index
      %wa = index.assume %wa0 [range(%wa0, 0, {2 * NQK - 2})] : index
      %wb0 = index.add %wa, %c1 : index
      %wb = index.assume %wb0 [range(%wb0, 1, {2 * NQK - 1})] : index
      %w0 = view.load %dw_view[%wa] : view<{2 * NQK}xf32> -> f32
      %w1 = view.load %dw_view[%wb] : view<{2 * NQK}xf32> -> f32
      %bb = view.load %dwb_view[%c] : view<{NQK}xf32> -> f32
      %p0 = scalar.fmaf %x_b2, %w0, %bb : f32
      %d0 = scalar.fmaf %x_b1, %w1, %p0 : f32
      %p1 = scalar.fmaf %x_b1, %w0, %bb : f32
      %d1 = scalar.fmaf %raw_b0, %w1, %p1 : f32
      %gi0 = index.add %row0, %i : index
      %gi = index.assume %gi0 [range(%gi0, 0, {NQK * D - 1})] : index
      %gj0 = index.add %gi, %c_tap : index
      %gj = index.assume %gj0 [range(%gj0, {NQK * D}, {2 * NQK * D - 1})] : index
      %g0h = view.load %grp_view[%gi] : view<{2 * NQK * D}xf16> -> f16
      %g1h = view.load %grp_view[%gj] : view<{2 * NQK * D}xf16> -> f16
      %g0 = scalar.extf %g0h : f16 to f32
      %g1 = scalar.extf %g1h : f16 to f32
      %a1 = scalar.fmaf %g0, %d0, %a : f32
      %a2 = scalar.fmaf %g1, %d1, %a1 : f32
      scf.yield %a2 : f32
    }}
    // q/k mix on the token's raw rows (dim o of this head)
    %mixed = scf.if %is_q -> (f32) {{
      %qi0 = index.add %gbase, %o : index
      %qi = index.assume %qi0 [range(%qi0, 0, {NQ - 1})] : index
      %qv = view.load %q_view[%token, %qi] : view<[%tokens]x{NQ}xf32> -> f32
      %kvh = index.div %g, %cGQA : index
      %kb = index.mul %kvh, %cD : index
      %ki0 = index.add %kb, %o : index
      %ki = index.assume %ki0 [range(%ki0, 0, {NK - 1})] : index
      %kv = view.load %k_view[%token, %ki] : view<[%tokens]x{NK}xf32> -> f32
      %s = scalar.addf %qv, %kv : f32
      %mq = scalar.fmaf %s, %half, %acc : f32
      scf.yield %mq : f32
    }} else {{
      %kvg0 = index.sub %g, %cNH : index
      %kvg = index.assume %kvg0 [range(%kvg0, 0, {NKV - 1})] : index
      %kb2 = index.mul %kvg, %cD : index
      %ki20 = index.add %kb2, %o : index
      %ki2 = index.assume %ki20 [range(%ki20, 0, {NK - 1})] : index
      %kv2 = view.load %k_view[%token, %ki2] : view<[%tokens]x{NK}xf32> -> f32
      %qh0 = index.mul %kvg, %cGQA : index
      %qsum = scf.for %j = [%c0 to %cGQA step %c1](%sa = %zero_f : f32) -> (f32) {{
        %qh = index.add %qh0, %j : index
        %qb = index.mul %qh, %cD : index
        %qj0 = index.add %qb, %o : index
        %qj = index.assume %qj0 [range(%qj0, 0, {NQ - 1})] : index
        %qvj = view.load %q_view[%token, %qj] : view<[%tokens]x{NQ}xf32> -> f32
        %sa2 = scalar.addf %sa, %qvj : f32
        scf.yield %sa2 : f32
      }}
      %inv_gqa = scalar.constant {1.0 / GQA} : f32
      %qmean = scalar.mulf %qsum, %inv_gqa : f32
      %s2 = scalar.addf %qmean, %kv2 : f32
      %mk = scalar.fmaf %s2, %half, %acc : f32
      scf.yield %mk : f32
    }}
    scf.yield %mixed : f32
  }} else {{
    scf.yield %zero_f : f32
  }}
  %sq = scalar.mulf %m, %m : f32
  %sum = kernel.workgroup.reduce<addf> %sq : f32
  %count = scalar.constant {float(D)} : f32
  %eps = scalar.constant 1.0e-24 : f32
  %mean = scalar.divf %sum, %count : f32
  %stable = scalar.addf %mean, %eps : f32
  %inv = scalar.rsqrtf %stable : f32
  %normed = scalar.mulf %m, %inv : f32
  scf.if %is_q {{
    %qo_view = buffer.view %qo[%zero] : buffer -> view<[%tokens]x{NQ}xf32>
    %qoi0 = index.add %gbase, %o : index
    %qoi = index.assume %qoi0 [range(%qoi0, 0, {NQ - 1})] : index
    view.store %normed, %qo_view[%token, %qoi] : f32, view<[%tokens]x{NQ}xf32>
  }} else {{
    %ko_view = buffer.view %ko[%zero] : buffer -> view<[%tokens]x{NK}xf32>
    %kg0 = index.sub %g, %cNH : index
    %kg = index.assume %kg0 [range(%kg0, 0, {NKV - 1})] : index
    %ksv = view.load %ks_view[%kg] : view<{NKV}xf32> -> f32
    %scaled = scalar.mulf %normed, %ksv : f32
    %kob = index.mul %kg, %cD : index
    %koi0 = index.add %kob, %o : index
    %koi = index.assume %koi0 [range(%koi0, 0, {NK - 1})] : index
    view.store %scaled, %ko_view[%token, %koi] : f32, view<[%tokens]x{NK}xf32>
  }}
  %pack = index.cmp ult, %g, %c2 : index
  scf.if %pack {{
    %v_view = buffer.view %v[%zero] : buffer -> view<[%tokens]x{NK}xf32>
    %v1_view = buffer.view %v1[%zero] : buffer -> view<[%tokens]x{V1}xf32>
    %v2_view = buffer.view %v2[%zero] : buffer -> view<[%tokens]x{V1}xf32>
    %first_half = index.cmp eq, %g, %c0 : index
    %vv = scf.if %first_half -> (f32) {{
      %a = view.load %v1_view[%token, %o] : view<[%tokens]x{V1}xf32> -> f32
      scf.yield %a : f32
    }} else {{
      %b = view.load %v2_view[%token, %o] : view<[%tokens]x{V1}xf32> -> f32
      scf.yield %b : f32
    }}
    %vbase = index.mul %g, %cD : index
    %vi0 = index.add %vbase, %o : index
    %vi = index.assume %vi0 [range(%vi0, 0, {NK - 1})] : index
    view.store %vv, %v_view[%token, %vi] : f32, view<[%tokens]x{NK}xf32>
  }}
  kernel.return
}}
""".replace("%c_tap", "%c_tap_off").replace("  %c0 = index.constant 0 : index\n  %c1 = index.constant 1 : index\n  %c2 = index.constant 2 : index\n  %cD",
                                            f"  %c0 = index.constant 0 : index\n  %c1 = index.constant 1 : index\n  %c2 = index.constant 2 : index\n  %c_tap_off = index.constant {NQK * D} : index\n  %cD", 1)


def commit(G):
    H, NQK, LB = G["H"], G["NQK"], G["LB"]
    NL, SL = G["slot_bytes"] // LB, LB // 4
    W = NQK + H
    CB = (W + 255) // 256
    spec = bool(os.environ.get("LLM_DRAFT")) and os.environ.get("LLM_DRAFT") != "null"
    guard = ("\n  %publish = func.call @g_gdn_publish(%metadata, %spans, %span) : (buffer, index, index) -> (i1)"
             "\n  %go_live = scalar.andi %go, %publish : i1") if spec else ""
    go = "%go_live" if spec else "%go"
    NQ = G["NQ"]
    return f"""
// Publish span state: new history = the last 2 rows of [old history | span raw q|k], new h row = the span's last h.
kernel.def export("g_zaya_commit") @g_zaya_commit(%spans: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %cblocks = index.constant {CB} : index
  kernel.launch.config workgroups(%spans, %cblocks, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %spans_arg: index, %layer_arg: index, %metadata: buffer, %origins: buffer, %arena: buffer, %q: buffer, %k: buffer, %h: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, {NL - 1})] : index
  %span_id = kernel.workgroup.id<x> : index
  %span = index.assume %span_id [lt(%span_id, %spans)] : index
  %thread_id = kernel.workitem.id<x> : index
  %thread = index.assume %thread_id [range(%thread_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %zero_f = scalar.constant 0.0 : f32
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c256 = index.constant 256 : index
  %cW = index.constant {W} : index
  %cNQ = index.constant {NQ} : index
  %cNQK = index.constant {NQK} : index
  %active, %length, %start32, %row, %first = func.call @g_gdn_span(%metadata, %spans, %span) : (buffer, index, index) -> (i1, index, i32, index, index)
  %cblk_id = kernel.workgroup.id<y> : index
  %cblk_off = index.mul %cblk_id, %c256 : index
  %c_raw = index.add %thread, %cblk_off : index
  %in_c = index.cmp ult, %c_raw, %cW : index
  %go = scalar.andi %active, %in_c : i1{guard}
  scf.if {go} {{
    %layer_stride = index.constant {LB} : offset
    %layer_bytes = index.scale %layer, %layer_stride : index, offset -> offset
    %reader, %writer, %fresh = func.call @g_gdn_slots(%origins, %row, %start32, %layer_bytes) : (buffer, index, i32, offset) -> (offset, offset, i1)
    %old_view = buffer.view %arena[%reader] : buffer -> view<{SL}xf32>
    %new_view = buffer.view %arena[%writer] : buffer -> view<{SL}xf32>
    %q_view = buffer.view %q[%zero] : buffer -> view<[%tokens]x{NQ}xf32>
    %k_view = buffer.view %k[%zero] : buffer -> view<[%tokens]x{G["NK"]}xf32>
    %h_view = buffer.view %h[%zero] : buffer -> view<[%tokens]x{H}xf32>
    %end0 = index.add %first, %length : index
    %last0 = index.sub %end0, %c1 : index
    %last = index.assume %last0 [lt(%last0, %tokens)] : index
    %is_qk = index.cmp ult, %c_raw, %cNQK : index
    scf.if %is_qk {{
      %c = index.assume %c_raw [range(%c_raw, 0, {NQK - 1})] : index
      %isq = index.cmp ult, %c, %cNQ : index
      %r1 = scf.if %isq -> (f32) {{
        %cq = index.assume %c [range(%c, 0, {NQ - 1})] : index
        %a = view.load %q_view[%last, %cq] : view<[%tokens]x{NQ}xf32> -> f32
        scf.yield %a : f32
      }} else {{
        %ck0 = index.sub %c, %cNQ : index
        %ck = index.assume %ck0 [range(%ck0, 0, {G["NK"] - 1})] : index
        %b = view.load %k_view[%last, %ck] : view<[%tokens]x{G["NK"]}xf32> -> f32
        scf.yield %b : f32
      }}
      %two = index.cmp uge, %length, %c2 : index
      %r0 = scf.if %two -> (f32) {{
        %last1 = index.max %last, %c1 : index
        %pv0 = index.sub %last1, %c1 : index
        %pv = index.assume %pv0 [lt(%pv0, %tokens)] : index
        %pr = scf.if %isq -> (f32) {{
          %cq2 = index.assume %c [range(%c, 0, {NQ - 1})] : index
          %a2 = view.load %q_view[%pv, %cq2] : view<[%tokens]x{NQ}xf32> -> f32
          scf.yield %a2 : f32
        }} else {{
          %ck20 = index.sub %c, %cNQ : index
          %ck2 = index.assume %ck20 [range(%ck20, 0, {G["NK"] - 1})] : index
          %b2 = view.load %k_view[%pv, %ck2] : view<[%tokens]x{G["NK"]}xf32> -> f32
          scf.yield %b2 : f32
        }}
        scf.yield %pr : f32
      }} else {{
        %ov = scf.if %fresh -> (f32) {{
          scf.yield %zero_f : f32
        }} else {{
          %oi0 = index.add %cNQK, %c : index
          %oi = index.assume %oi0 [range(%oi0, {NQK}, {2 * NQK - 1})] : index
          %o1 = view.load %old_view[%oi] : view<{SL}xf32> -> f32
          scf.yield %o1 : f32
        }}
        scf.yield %ov : f32
      }}
      %ni0 = index.add %cNQK, %c : index
      %ni = index.assume %ni0 [range(%ni0, {NQK}, {2 * NQK - 1})] : index
      view.store %r0, %new_view[%c] : f32, view<{SL}xf32>
      view.store %r1, %new_view[%ni] : f32, view<{SL}xf32>
    }} else {{
      %hc0 = index.sub %c_raw, %cNQK : index
      %hc = index.assume %hc0 [range(%hc0, 0, {H - 1})] : index
      %hv = view.load %h_view[%last, %hc] : view<[%tokens]x{H}xf32> -> f32
      %hi0 = index.add %c_raw, %cNQK : index
      %hi = index.assume %hi0 [range(%hi0, {2 * NQK}, {2 * NQK + H - 1})] : index
      view.store %hv, %new_view[%hi] : f32, view<{SL}xf32>
    }}
  }}
  kernel.return
}}
"""


def router(G):
    RH, NE, eps = G["RH"], G["NE"], G["eps"]
    assert RH == 256
    T = []
    for zero in (False, True):
        name = "g_zaya_r_mix0" if zero else "g_zaya_r_mix"
        args = "%tokens_arg: index, %r: buffer, %rb: buffer, %rprev: buffer, %fn: buffer, %z: buffer" if zero else \
               "%tokens_arg: index, %r: buffer, %rb: buffer, %eda: buffer, %rprev: buffer, %fn: buffer, %z: buffer"
        mix = "" if zero else f"""  %eda_view = buffer.view %eda[%zero] : buffer -> view<{RH}xf32>
  %ev = view.load %eda_view[%lane] : view<{RH}xf32> -> f32
  %pv = view.load %rp_view[%token, %lane] : view<[%tokens]x{RH}xf32> -> f32
  %rv = scalar.fmaf %ev, %pv, %rv0 : f32
"""
        T.append(f"""
// router input: r = gate_inp h + b{"" if zero else " + eda * rprev"}; rprev <- r; z = rmsnorm(r) * ffn_norm
kernel.def export("{name}") @{name}(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch({args}) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, {RH - 1})] : index
  %zero = index.constant 0 : offset
  %r_view = buffer.view %r[%zero] : buffer -> view<[%tokens]x{RH}xf32>
  %rp_view = buffer.view %rprev[%zero] : buffer -> view<[%tokens]x{RH}xf32>
  %z_view = buffer.view %z[%zero] : buffer -> view<[%tokens]x{RH}xf32>
  %rb_view = buffer.view %rb[%zero] : buffer -> view<{RH}xf32>
  %fn_view = buffer.view %fn[%zero] : buffer -> view<{RH}xf32>
  %ra = view.load %r_view[%token, %lane] : view<[%tokens]x{RH}xf32> -> f32
  %bv = view.load %rb_view[%lane] : view<{RH}xf32> -> f32
  %rv{"" if zero else "0"} = scalar.addf %ra, %bv : f32
{mix}  view.store %rv, %rp_view[%token, %lane] : f32, view<[%tokens]x{RH}xf32>
  %sq = scalar.mulf %rv, %rv : f32
  %sum = kernel.workgroup.reduce<addf> %sq : f32
  %count = scalar.constant {float(RH)} : f32
  %eps = scalar.constant {eps} : f32
  %mean = scalar.divf %sum, %count : f32
  %stable = scalar.addf %mean, %eps : f32
  %inv = scalar.rsqrtf %stable : f32
  %fv = view.load %fn_view[%lane] : view<{RH}xf32> -> f32
  %rn = scalar.mulf %rv, %inv : f32
  %zv = scalar.mulf %rn, %fv : f32
  view.store %zv, %z_view[%token, %lane] : f32, view<[%tokens]x{RH}xf32>
  kernel.return
}}
""")
    T.append(f"""
// z = gelu_tanh(z + b) (ggml_gelu)
kernel.def export("g_zaya_bias_gelu") @g_zaya_bias_gelu(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %z: buffer, %b: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, {RH - 1})] : index
  %zero = index.constant 0 : offset
  %z_view = buffer.view %z[%zero] : buffer -> view<[%tokens]x{RH}xf32>
  %b_view = buffer.view %b[%zero] : buffer -> view<{RH}xf32>
  %zv = view.load %z_view[%token, %lane] : view<[%tokens]x{RH}xf32> -> f32
  %bv = view.load %b_view[%lane] : view<{RH}xf32> -> f32
  %x = scalar.addf %zv, %bv : f32
  %x2 = scalar.mulf %x, %x : f32
  %x3 = scalar.mulf %x2, %x : f32
  %k1 = scalar.constant 0.044715 : f32
  %k2 = scalar.constant 0.7978845608028654 : f32
  %inner0 = scalar.fmaf %k1, %x3, %x : f32
  %inner = scalar.mulf %inner0, %k2 : f32
  %th = scalar.tanhf<afn> %inner : f32
  %one = scalar.constant 1.0 : f32
  %halfc = scalar.constant 0.5 : f32
  %onep = scalar.addf %one, %th : f32
  %hx = scalar.mulf %halfc, %x : f32
  %y = scalar.mulf %hx, %onep : f32
  view.store %y, %z_view[%token, %lane] : f32, view<[%tokens]x{RH}xf32>
  kernel.return
}}
""")
    NE1 = NE + 1
    T.append(f"""
// top-1 pick with the skip slot: softmax over {NE1} logits; e = argmax(p[:{NE}] + bias[:{NE}]) (first on ties);
// keep = p[e] + bias[e] > p[{NE}] + bias[{NE}]; ids[t] = e, wts[t] = keep ? p[e] : 0. One lane per token.
kernel.def export("g_zaya_pick") @g_zaya_pick(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c32 = index.constant 32 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c32, %c1, %c1) : index
}} launch(%tokens_arg: index, %lg: buffer, %bias: buffer, %ids: buffer, %wts: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %lane_id = kernel.workitem.id<x> : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %cE = index.constant {NE} : index
  %cE1 = index.constant {NE1} : index
  %lane0 = index.cmp eq, %lane_id, %c0 : index
  scf.if %lane0 {{
    %lg_view = buffer.view %lg[%zero] : buffer -> view<[%tokens]x{NE1}xf32>
    %b_view = buffer.view %bias[%zero] : buffer -> view<{NE1}xf32>
    %ids_view = buffer.view %ids[%zero] : buffer -> view<[%tokens]xi32>
    %wts_view = buffer.view %wts[%zero] : buffer -> view<[%tokens]xf32>
    %neg = scalar.constant -3.0e38 : f32
    %zero_f = scalar.constant 0.0 : f32
    %mx = scf.for %i = [%c0 to %cE1 step %c1](%a = %neg : f32) -> (f32) {{
      %ib = index.assume %i [range(%i, 0, {NE})] : index
      %l = view.load %lg_view[%token, %ib] : view<[%tokens]x{NE1}xf32> -> f32
      %a2 = scalar.maxnumf %a, %l : f32
      scf.yield %a2 : f32
    }}
    %sum = scf.for %i2 = [%c0 to %cE1 step %c1](%s = %zero_f : f32) -> (f32) {{
      %ib2 = index.assume %i2 [range(%i2, 0, {NE})] : index
      %l2 = view.load %lg_view[%token, %ib2] : view<[%tokens]x{NE1}xf32> -> f32
      %d = scalar.subf %l2, %mx : f32
      %e = scalar.expf<afn> %d : f32
      %s2 = scalar.addf %s, %e : f32
      scf.yield %s2 : f32
    }}
    %best, %bval, %bp = scf.for %i3 = [%c0 to %cE step %c1](%be = %c0 : index, %bv = %neg : f32, %bpp = %zero_f : f32) -> (index, f32, f32) {{
      %ib3 = index.assume %i3 [range(%i3, 0, {NE - 1})] : index
      %l3 = view.load %lg_view[%token, %ib3] : view<[%tokens]x{NE1}xf32> -> f32
      %d3 = scalar.subf %l3, %mx : f32
      %e3 = scalar.expf<afn> %d3 : f32
      %p3 = scalar.divf %e3, %sum : f32
      %bb3 = view.load %b_view[%ib3] : view<{NE1}xf32> -> f32
      %sc3 = scalar.addf %p3, %bb3 : f32
      %gt = scalar.cmpf ogt, %sc3, %bv : f32
      %ne = scf.select %gt, %i3, %be : index
      %nv = scf.select %gt, %sc3, %bv : f32
      %np = scf.select %gt, %p3, %bpp : f32
      scf.yield %ne, %nv, %np : index, f32, f32
    }}
    %lsk = view.load %lg_view[%token, {NE}] : view<[%tokens]x{NE1}xf32> -> f32
    %dsk = scalar.subf %lsk, %mx : f32
    %esk = scalar.expf<afn> %dsk : f32
    %psk = scalar.divf %esk, %sum : f32
    %bsk = view.load %b_view[{NE}] : view<{NE1}xf32> -> f32
    %ssk = scalar.addf %psk, %bsk : f32
    %keep = scalar.cmpf ogt, %bval, %ssk : f32
    %w = scf.select %keep, %bp, %zero_f : f32
    %eb = index.assume %best [range(%best, 0, {NE - 1})] : index
    %e32 = index.cast %eb : index to i32
    view.store %e32, %ids_view[%token] : i32, view<[%tokens]xi32>
    view.store %w, %wts_view[%token] : f32, view<[%tokens]xf32>
  }}
  kernel.return
}}
""")
    return "\n".join(T)


def kernels(cfg, with_slot=True):
    G = geometry(cfg)
    return "\n".join(([SLOT] if with_slot else []) + [in_scale(G), res_norm(G), prev_h(G), cca(G), commit(G), router(G)])


if __name__ == "__main__":   # emit for a quick compile check: python gen_zaya.py cfg.json > out.loom
    import json
    import sys
    print(kernels(json.load(open(sys.argv[1]))))

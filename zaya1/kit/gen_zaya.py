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
  // stage 1: this lane's channel, both depthwise taps -> workgroup memory (computed once, not once per output lane)
  %dws_bytes = index.constant {2 * D * 4} : offset
  %dws = buffer.alloca<workgroup> align(16) %dws_bytes : buffer
  %dws_view = buffer.view %dws[%zero] : buffer -> view<2x{D}xf32>
  %dw0v, %dw1v = scf.if %live -> (f32, f32) {{
{_span_prelude(NL, "    ")}    %slot_view = buffer.view %arena[%reader] : buffer -> view<{SL}xf32>
    %c = index.assume %ch [range(%ch, 0, {NQK - 1})] : index
{back("b2", 2, "    ")}{back("b1", 1, "    ")}{raw("b0", "%token", "%c", "    ")}    %wa0 = index.mul %c, %c2 : index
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
    scf.yield %d0, %d1 : f32, f32
  }} else {{
    scf.yield %zero_f, %zero_f : f32, f32
  }}
  view.store %dw0v, %dws_view[0, %o] : f32, view<2x{D}xf32>
  view.store %dw1v, %dws_view[1, %o] : f32, view<2x{D}xf32>
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  // stage 2: grouped conv output for channel %ch from the group's shared taps
  %m = scf.if %live -> (f32) {{
    %bias_o = view.load %grpb_view[%ch] : view<{NQK}xf32> -> f32
    %row0 = index.mul %ch, %cD : index
    %acc = scf.for %i = [%c0 to %cD step %c1](%a = %bias_o : f32) -> (f32) {{
      %ib = index.assume %i [range(%i, 0, {D - 1})] : index
      %d0s = view.load %dws_view[0, %ib] : view<2x{D}xf32> -> f32
      %d1s = view.load %dws_view[1, %ib] : view<2x{D}xf32> -> f32
      %gi0 = index.add %row0, %ib : index
      %gi = index.assume %gi0 [range(%gi0, 0, {NQK * D - 1})] : index
      %gj0 = index.add %gi, %c_tap : index
      %gj = index.assume %gj0 [range(%gj0, {NQK * D}, {2 * NQK * D - 1})] : index
      %g0h = view.load %grp_view[%gi] : view<{2 * NQK * D}xf16> -> f16
      %g1h = view.load %grp_view[%gj] : view<{2 * NQK * D}xf16> -> f16
      %g0 = scalar.extf %g0h : f16 to f32
      %g1 = scalar.extf %g1h : f16 to f32
      %a1 = scalar.fmaf %g0, %d0s, %a : f32
      %a2 = scalar.fmaf %g1, %d1s, %a1 : f32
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
    fused = os.environ.get("ZAYA_ROUTER_FUSED", "1") not in ("", "0")
    return "\n".join(([SLOT] if with_slot else []) + [in_scale(G), res_norm(G), prev_h(G), cca(G), commit(G), router(G)] + ([router_fused(G)] if fused else []))


if __name__ == "__main__":   # emit for a quick compile check: python gen_zaya.py cfg.json > out.loom
    import json
    import sys
    print(kernels(json.load(open(sys.argv[1]))))


# ---- fused router (one launch per token per layer): replaces r_mix + 3 matvecs + 2 bias_gelu + pick ----
def _q4k_dot_func(rows, K=256):
    """func @g_zaya_q4k_r{rows}(w, row, xs) -> f32: row `row` (one Q4_K superblock of K = 256) of a [rows x 256]
    Q4_K matrix dotted with xs (workgroup memory, 256 f32). ggml dequantize_row_q4_K; serial over the 256 values."""
    assert K == 256
    WB = rows * 144
    L = []
    e = L.append
    e(f"""func.def inline @g_zaya_q4k_r{rows}(%w: buffer, %row: index, %xs: buffer) -> (f32) {{
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c4 = index.constant 4 : index
  %c16 = index.constant 16 : index
  %c32 = index.constant 32 : index
  %c144 = index.constant 144 : index
  %i0 = scalar.constant 0 : i32
  %i4 = scalar.constant 4 : i32
  %i6 = scalar.constant 6 : i32
  %i15 = scalar.constant 15 : i32
  %i63 = scalar.constant 63 : i32
  %w8 = buffer.view %w[%zero] : buffer -> view<{WB}xi8>
  %w16 = buffer.view %w[%zero] : buffer -> view<{WB // 2}xf16>
  %x_view = buffer.view %xs[%zero] : buffer -> view<256xf32>
  %rb = index.assume %row [range(%row, 0, {rows - 1})] : index
  %sbb = index.mul %rb, %c144 : index
  %d_at = index.div %sbb, %c2 : index
  %d16 = view.load %w16[%d_at] : view<{WB // 2}xf16> -> f16
  %d = scalar.extf %d16 : f16 to f32
  %dm_at = index.add %d_at, %c1 : index
  %dm16 = view.load %w16[%dm_at] : view<{WB // 2}xf16> -> f16
  %dmin = scalar.extf %dm16 : f16 to f32
  %sc0 = index.add %sbb, %c4 : index
  %qs0 = index.add %sbb, %c16 : index
  %fzero = scalar.constant 0.0 : f32""")

    def u8(name, k):
        e(f"  %{name}_at = index.add %sc0, %c{k} : index" if k in (0, 1, 2, 4, 16, 32) else
          f"  %{name}_k = index.constant {k} : index\n  %{name}_at = index.add %sc0, %{name}_k : index")
        e(f"  %{name}_i8 = view.load %w8[%{name}_at] : view<{WB}xi8> -> i8")
        e(f"  %{name} = scalar.extui %{name}_i8 : i8 to i32")

    def scale_min(j, tag):
        if j < 4:
            u8(f"bs_{tag}", j); u8(f"bm_{tag}", j + 4)
            e(f"  %sci_{tag} = scalar.andi %bs_{tag}, %i63 : i32")
            e(f"  %mni_{tag} = scalar.andi %bm_{tag}, %i63 : i32")
        else:
            u8(f"b4_{tag}", j + 4); u8(f"bl_{tag}", j - 4); u8(f"bj_{tag}", j)
            e(f"  %lo_{tag} = scalar.andi %b4_{tag}, %i15 : i32")
            e(f"  %hs_{tag} = scalar.shrui %bl_{tag}, %i6 : i32")
            e(f"  %hs4_{tag} = scalar.shli %hs_{tag}, %i4 : i32")
            e(f"  %sci_{tag} = scalar.ori %lo_{tag}, %hs4_{tag} : i32")
            e(f"  %mlo_{tag} = scalar.shrui %b4_{tag}, %i4 : i32")
            e(f"  %mh_{tag} = scalar.shrui %bj_{tag}, %i6 : i32")
            e(f"  %mh4_{tag} = scalar.shli %mh_{tag}, %i4 : i32")
            e(f"  %mni_{tag} = scalar.ori %mlo_{tag}, %mh4_{tag} : i32")
        e(f"  %scf_{tag} = scalar.uitofp %sci_{tag} : i32 to f32")
        e(f"  %mnf_{tag} = scalar.uitofp %mni_{tag} : i32 to f32")
        e(f"  %dd_{tag} = scalar.mulf %d, %scf_{tag} : f32")
        e(f"  %mm_{tag} = scalar.mulf %dmin, %mnf_{tag} : f32")

    prev = "%fzero"
    for p in range(4):
        scale_min(2 * p, f"a{p}"); scale_min(2 * p + 1, f"b{p}")
        e(f"  %qp{p}_k = index.constant {32 * p} : index\n  %q_p{p} = index.add %qs0, %qp{p}_k : index")
        e(f"  %x_p{p} = index.constant {64 * p} : index")
        e(f"""  %acc_p{p} = scf.for %l{p} = [%c0 to %c32 step %c1](%pa{p} = {prev} : f32) -> (f32) {{
    %qa{p} = index.add %q_p{p}, %l{p} : index
    %qi8{p} = view.load %w8[%qa{p}] : view<{WB}xi8> -> i8
    %qi{p} = scalar.extui %qi8{p} : i8 to i32
    %lo{p} = scalar.andi %qi{p}, %i15 : i32
    %hi{p} = scalar.shrui %qi{p}, %i4 : i32
    %lof{p} = scalar.uitofp %lo{p} : i32 to f32
    %hif{p} = scalar.uitofp %hi{p} : i32 to f32
    %xla0{p} = index.add %x_p{p}, %l{p} : index
    %xla{p} = index.assume %xla0{p} [range(%xla0{p}, 0, 255)] : index
    %xha0{p} = index.add %xla{p}, %c32 : index
    %xha{p} = index.assume %xha0{p} [range(%xha0{p}, 0, 255)] : index
    %xl{p} = view.load %x_view[%xla{p}] : view<256xf32> -> f32
    %xh{p} = view.load %x_view[%xha{p}] : view<256xf32> -> f32
    %wl0{p} = scalar.mulf %dd_a{p}, %lof{p} : f32
    %wl{p} = scalar.subf %wl0{p}, %mm_a{p} : f32
    %wh0{p} = scalar.mulf %dd_b{p}, %hif{p} : f32
    %wh{p} = scalar.subf %wh0{p}, %mm_b{p} : f32
    %t1{p} = scalar.fmaf %wl{p}, %xl{p}, %pa{p} : f32
    %t2{p} = scalar.fmaf %wh{p}, %xh{p}, %t1{p} : f32
    scf.yield %t2{p} : f32
  }}""")
        prev = f"%acc_p{p}"
    e(f"  func.return {prev} : f32\n}}")
    return "\n".join(L)


def _gelu(x, tag, ind="    "):
    return f"""{ind}%x2{tag} = scalar.mulf {x}, {x} : f32
{ind}%x3{tag} = scalar.mulf %x2{tag}, {x} : f32
{ind}%in0{tag} = scalar.fmaf %k1, %x3{tag}, {x} : f32
{ind}%in{tag} = scalar.mulf %in0{tag}, %k2 : f32
{ind}%th{tag} = scalar.tanhf<afn> %in{tag} : f32
{ind}%op{tag} = scalar.addf %one, %th{tag} : f32
{ind}%hx{tag} = scalar.mulf %halfc, {x} : f32
{ind}%gl{tag} = scalar.mulf %hx{tag}, %op{tag} : f32
"""


def router_fused(G):
    RH, NE, eps = G["RH"], G["NE"], G["eps"]
    NE1 = NE + 1
    T = [_q4k_dot_func(RH), _q4k_dot_func(NE1)]
    for eda in (True, False):
        name = "g_zaya_router" if eda else "g_zaya_router0"
        args = ("%tokens_arg: index, %r: buffer, %rb: buffer, " + ("%eda: buffer, " if eda else "") +
                "%rprev: buffer, %fn: buffer, %g1: buffer, %g1b: buffer, %m2: buffer, %m2b: buffer, %m4: buffer, "
                "%bias: buffer, %ids: buffer, %wts: buffer")
        mix = f"""  %eda_view = buffer.view %eda[%zero] : buffer -> view<{RH}xf32>
  %ev = view.load %eda_view[%lane] : view<{RH}xf32> -> f32
  %pv = view.load %rp_view[%token, %lane] : view<[%tokens]x{RH}xf32> -> f32
  %rv = scalar.fmaf %ev, %pv, %rv0 : f32
""" if eda else "  %rv = scalar.addf %rv0, %zero_f : f32\n"
        T.append(f"""
// ZAYA router for one token, one launch: r = gate_inp h (input) + b{" + eda * rprev" if eda else ""}; rprev <- r;
// z = rmsnorm(r) * ffn_norm; z1 = gelu(ffn_gate z + b); z2 = gelu(mlp2 z1 + b); lg = mlp4 z2 (17); top-1 pick with the
// skip slot -> ids[t], wts[t]. The 256-wide Q4_K matrices are read in-kernel (g_zaya_q4k_r*); stages meet in
// workgroup memory.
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
  %zero_f = scalar.constant 0.0 : f32
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %k1 = scalar.constant 0.044715 : f32
  %k2 = scalar.constant 0.7978845608028654 : f32
  %one = scalar.constant 1.0 : f32
  %halfc = scalar.constant 0.5 : f32
  %vb = index.constant {RH * 4} : offset
  %zs = buffer.alloca<workgroup> align(16) %vb : buffer
  %z1s = buffer.alloca<workgroup> align(16) %vb : buffer
  %z2s = buffer.alloca<workgroup> align(16) %vb : buffer
  %lgb = index.constant {32 * 4} : offset
  %lgs = buffer.alloca<workgroup> align(16) %lgb : buffer
  %zs_view = buffer.view %zs[%zero] : buffer -> view<{RH}xf32>
  %z1_view = buffer.view %z1s[%zero] : buffer -> view<{RH}xf32>
  %z2_view = buffer.view %z2s[%zero] : buffer -> view<{RH}xf32>
  %lg_view = buffer.view %lgs[%zero] : buffer -> view<32xf32>
  %r_view = buffer.view %r[%zero] : buffer -> view<[%tokens]x{RH}xf32>
  %rp_view = buffer.view %rprev[%zero] : buffer -> view<[%tokens]x{RH}xf32>
  %rb_view = buffer.view %rb[%zero] : buffer -> view<{RH}xf32>
  %fn_view = buffer.view %fn[%zero] : buffer -> view<{RH}xf32>
  %g1b_view = buffer.view %g1b[%zero] : buffer -> view<{RH}xf32>
  %m2b_view = buffer.view %m2b[%zero] : buffer -> view<{RH}xf32>
  %ra = view.load %r_view[%token, %lane] : view<[%tokens]x{RH}xf32> -> f32
  %bv = view.load %rb_view[%lane] : view<{RH}xf32> -> f32
  %rv0 = scalar.addf %ra, %bv : f32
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
  view.store %zv, %zs_view[%lane] : f32, view<{RH}xf32>
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %y1 = func.call @g_zaya_q4k_r{RH}(%g1, %lane, %zs) : (buffer, index, buffer) -> (f32)
  %b1 = view.load %g1b_view[%lane] : view<{RH}xf32> -> f32
  %y1b = scalar.addf %y1, %b1 : f32
{_gelu("%y1b", "a", "  ")}  view.store %gla, %z1_view[%lane] : f32, view<{RH}xf32>
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %y2 = func.call @g_zaya_q4k_r{RH}(%m2, %lane, %z1s) : (buffer, index, buffer) -> (f32)
  %b2 = view.load %m2b_view[%lane] : view<{RH}xf32> -> f32
  %y2b = scalar.addf %y2, %b2 : f32
{_gelu("%y2b", "b", "  ")}  view.store %glb, %z2_view[%lane] : f32, view<{RH}xf32>
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %cE1 = index.constant {NE1} : index
  %has_lg = index.cmp ult, %lane, %cE1 : index
  scf.if %has_lg {{
    %lr = index.assume %lane [range(%lane, 0, {NE})] : index
    %y4 = func.call @g_zaya_q4k_r{NE1}(%m4, %lr, %z2s) : (buffer, index, buffer) -> (f32)
    view.store %y4, %lg_view[%lr] : f32, view<32xf32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %lane0 = index.cmp eq, %lane, %c0 : index
  scf.if %lane0 {{
{_pick_body(NE, "%lg_view", "view<32xf32>", "    ")}  }}
  kernel.return
}}
""")
    return "\n".join(T)


def _pick_body(NE, lg, lgty, ind):
    NE1 = NE + 1
    return f"""{ind}%b_view = buffer.view %bias[%zero] : buffer -> view<{NE1}xf32>
{ind}%ids_view = buffer.view %ids[%zero] : buffer -> view<[%tokens]xi32>
{ind}%wts_view = buffer.view %wts[%zero] : buffer -> view<[%tokens]xf32>
{ind}%cE = index.constant {NE} : index
{ind}%cE1p = index.constant {NE1} : index
{ind}%neg = scalar.constant -3.0e38 : f32
{ind}%mx = scf.for %i = [%c0 to %cE1p step %c1](%a = %neg : f32) -> (f32) {{
{ind}  %ib = index.assume %i [range(%i, 0, {NE})] : index
{ind}  %l = view.load {lg}[%ib] : {lgty} -> f32
{ind}  %a2 = scalar.maxnumf %a, %l : f32
{ind}  scf.yield %a2 : f32
{ind}}}
{ind}%sum = scf.for %i2 = [%c0 to %cE1p step %c1](%s = %zero_f : f32) -> (f32) {{
{ind}  %ib2 = index.assume %i2 [range(%i2, 0, {NE})] : index
{ind}  %l2 = view.load {lg}[%ib2] : {lgty} -> f32
{ind}  %d = scalar.subf %l2, %mx : f32
{ind}  %e = scalar.expf<afn> %d : f32
{ind}  %s2 = scalar.addf %s, %e : f32
{ind}  scf.yield %s2 : f32
{ind}}}
{ind}%best, %bval, %bp = scf.for %i3 = [%c0 to %cE step %c1](%be = %c0 : index, %bv = %neg : f32, %bpp = %zero_f : f32) -> (index, f32, f32) {{
{ind}  %ib3 = index.assume %i3 [range(%i3, 0, {NE - 1})] : index
{ind}  %l3 = view.load {lg}[%ib3] : {lgty} -> f32
{ind}  %d3 = scalar.subf %l3, %mx : f32
{ind}  %e3 = scalar.expf<afn> %d3 : f32
{ind}  %p3 = scalar.divf %e3, %sum : f32
{ind}  %bb3 = view.load %b_view[%ib3] : view<{NE1}xf32> -> f32
{ind}  %sc3 = scalar.addf %p3, %bb3 : f32
{ind}  %gt = scalar.cmpf ogt, %sc3, %bv : f32
{ind}  %ne = scf.select %gt, %i3, %be : index
{ind}  %nv = scf.select %gt, %sc3, %bv : f32
{ind}  %np = scf.select %gt, %p3, %bpp : f32
{ind}  scf.yield %ne, %nv, %np : index, f32, f32
{ind}}}
{ind}%cNEi = index.constant {NE} : index
{ind}%lsk = view.load {lg}[%cNEi] : {lgty} -> f32
{ind}%dsk = scalar.subf %lsk, %mx : f32
{ind}%esk = scalar.expf<afn> %dsk : f32
{ind}%psk = scalar.divf %esk, %sum : f32
{ind}%bsk = view.load %b_view[%cNEi] : view<{NE1}xf32> -> f32
{ind}%ssk = scalar.addf %psk, %bsk : f32
{ind}%keep = scalar.cmpf ogt, %bval, %ssk : f32
{ind}%w = scf.select %keep, %bp, %zero_f : f32
{ind}%eb = index.assume %best [range(%best, 0, {NE - 1})] : index
{ind}%e32 = index.cast %eb : index to i32
{ind}view.store %e32, %ids_view[%token] : i32, view<[%tokens]xi32>
{ind}view.store %w, %wts_view[%token] : f32, view<[%tokens]xf32>
"""

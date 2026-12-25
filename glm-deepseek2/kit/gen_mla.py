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
"""GLM-4.7-Flash (deepseek2) absorbed-MLA attention over the loom-port-llm starter's PAGED KV pool (engine#3221).

Cache row per token per layer = 576 f16: c_kv (512, rmsnorm(.) * kv_a_norm) ++ k_pe (64, roped). Split 288/288 across the
starter's two planes (PORT-PLAN.md "KV layout decision"): K plane = c_kv[0:288], V plane = c_kv[288:512] ++ k_pe[0:64];
POS_BYTES = 576, addressed by the starter's own g_kv_offset (16-position pages, origins records).

  g_mla_store               one token's row into both planes (after the query/kv chain made c_kv and k_pe)
  g_mla_attention_split     per (token, split): 20 waves = 20 query heads; lane l holds query dims l*9..l*9+8 of each
                            plane half; per position a subgroup reduce, online softmax; latent (512) partials per split
  g_mla_attention_combine   per (token, head): merge the splits -> out_lat[token][head][512]
The query given to the split kernel is qcat[token][head][576] = q_lat (k_b-absorbed q_nope, 512) ++ roped q_pe (64);
scale 1/sqrt(256) (key_length_mla), as mla_absorbed_oracle.py.
"""

QH, LAT, PE = 20, 512, 64
ROW = LAT + PE          # 576
HALF = ROW // 2         # 288 per plane
PL = HALF // 32         # 9 values per lane per plane
VLAT = LAT - HALF       # 224 latent values in the V plane
KEYS_PER_SPLIT = 32


def kv_offset_func(pos_bytes=HALF * 2):
    """A copy of the starter's COMMON g_kv_offset with this model's POS_BYTES (for standalone tests; in a package the
    starter's own copy is used)."""
    return f"""
func.def inline @g_kv_offset(%origins: buffer, %row: index, %position: index, %blocks: index, %plane: index, %pool: index) -> (offset) {{
  %c1 = index.constant 1 : index
  %c16 = index.constant 16 : index
  %record_stride = index.constant 40 : offset
  %position_bytes = index.constant {pos_bytes} : offset
  %bounded_row = index.assume %row [range(%row, 0, 2147483646)] : index
  %bounded_position = index.assume %position [range(%position, 0, 262143)] : index
  %record_offset = index.scale %bounded_row, %record_stride : index, offset -> offset
  %records = buffer.view %origins[%record_offset] : buffer -> view<5xi64>
  %map64 = view.load %records[4] : view<5xi64> -> i64
  %map_bound = scalar.assume %map64 [range(%map64, 0, 9223372036854775807)] : i64
  %map_origin = index.cast %map_bound : i64 to offset
  %page_value = index.div %bounded_position, %c16 : index
  %last = index.sub %blocks, %c1 : index
  %page = index.assume %page_value [range(%page_value, 0, %last), lt(%page_value, %blocks)] : index
  %map = buffer.view %origins[%map_origin] : buffer -> view<[%blocks]xi32>
  %physical32 = view.load %map[%page] : view<[%blocks]xi32> -> i32
  %bounded_physical = scalar.assume %physical32 [range(%physical32, 0, 134217727)] : i32
  %physical = index.cast %bounded_physical : i32 to index
  %page_base = index.mul %physical, %c16 : index
  %within = index.rem %bounded_position, %c16 : index
  %slot = index.add %page_base, %within : index
  %plane_slot = index.madd %plane, %pool, %slot : index
  %bytes = index.scale %plane_slot, %position_bytes : index, offset -> offset
  func.return %bytes : offset
}}
"""


def _token_header(extra_consts=""):
    return f"""  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, 63)] : index
  %context = index.assume %context_arg [range(%context_arg, 16, 262144)] : index
  %pool = index.assume %pool_arg [range(%pool_arg, 16, 2147483584)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c15 = index.constant 15 : index
  %c16 = index.constant 16 : index
  %c0_i32 = scalar.constant 0 : i32
  %zero_f = scalar.constant 0.0 : f32
{extra_consts}"""


def _info(ind="  "):
    return f"""{ind}%info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
{ind}%row32 = view.load %info_view[%token, 0] : view<[%tokens]x4xi32> -> i32
{ind}%position32 = view.load %info_view[%token, 1] : view<[%tokens]x4xi32> -> i32
{ind}%live32 = view.load %info_view[%token, 2] : view<[%tokens]x4xi32> -> i32
{ind}%live = scalar.cmpi ne, %live32, %c0_i32 : i32
"""


def _where(ind):
    return f"""{ind}%row_bound = scalar.assume %row32 [range(%row32, 0, 2147483646)] : i32
{ind}%row = index.cast %row_bound : i32 to index
{ind}%position_bound = scalar.assume %position32 [range(%position32, 0, 262143)] : i32
{ind}%position = index.cast %position_bound : i32 to index
{ind}%padded = index.add %context, %c15 : index
{ind}%blocks = index.div %padded, %c16 : index
{ind}%k_plane = index.mul %layer, %c2 : index
{ind}%pos_bytes = index.constant {HALF * 2} : offset
{ind}%plane_stride = index.scale %pool, %pos_bytes : index, offset -> offset
"""


def store():
    return f"""
// one token's MLA cache row (c_kv 512 ++ k_pe 64, f16) into its K plane (c_kv[0:288]) and V plane (c_kv[288:512] ++ k_pe)
kernel.def export("g_mla_store") @g_mla_store(%tokens: index) {{
  %c1 = index.constant 1 : index
  %ch = index.constant {HALF} : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%ch, %c1, %c1) : index
}} launch(%tokens_arg: index, %layer_arg: index, %context_arg: index, %pool_arg: index, %ckv: buffer, %kpe: buffer, %info: buffer, %origins: buffer, %arena: buffer) {{
{_token_header()}  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %j_id = kernel.workitem.id<x> : index
  %j = index.assume %j_id [range(%j_id, 0, {HALF - 1})] : index
{_info()}  scf.if %live {{
{_where("    ")}    %k_off = func.call @g_kv_offset(%origins, %row, %position, %blocks, %k_plane, %pool) : (buffer, index, index, index, index, index) -> (offset)
    %v_off = index.add %k_off, %plane_stride : offset
    %kc = buffer.view %arena[%k_off] : buffer -> view<{HALF}xf16>
    %vc = buffer.view %arena[%v_off] : buffer -> view<{HALF}xf16>
    %ckv_view = buffer.view %ckv[%zero] : buffer -> view<[%tokens]x{LAT}xf32>
    %kpe_view = buffer.view %kpe[%zero] : buffer -> view<[%tokens]x{PE}xf32>
    %a = view.load %ckv_view[%token, %j] : view<[%tokens]x{LAT}xf32> -> f32
    %ah = scalar.fptrunc %a : f32 to f16
    view.store %ah, %kc[%j] : f16, view<{HALF}xf16>
    %cvl = index.constant {VLAT} : index
    %is_lat = index.cmp ult, %j, %cvl : index
    %b = scf.if %is_lat -> (f32) {{
      %cH = index.constant {HALF} : index
      %lj0 = index.add %j, %cH : index
      %lj = index.assume %lj0 [range(%lj0, {HALF}, {LAT - 1})] : index
      %bl = view.load %ckv_view[%token, %lj] : view<[%tokens]x{LAT}xf32> -> f32
      scf.yield %bl : f32
    }} else {{
      %pj0 = index.sub %j, %cvl : index
      %pj = index.assume %pj0 [range(%pj0, 0, {PE - 1})] : index
      %bp = view.load %kpe_view[%token, %pj] : view<[%tokens]x{PE}xf32> -> f32
      scf.yield %bp : f32
    }}
    %bh = scalar.fptrunc %b : f32 to f16
    view.store %bh, %vc[%j] : f16, view<{HALF}xf16>
  }}
  kernel.return
}}
"""


def split(S=16, scale=1.0 / 16.0):
    acc_args = ", ".join([f"%ak{j}_i = %zero_f : f32" for j in range(PL)] + [f"%av{j}_i = %zero_f : f32" for j in range(PL)])
    acc_tys = ", ".join(["f32"] * (2 * PL + 2))
    loads = []
    for j in range(PL):
        loads.append(f"""      %ki{j}0 = index.add %lbase, %c{j}x : index
      %ki{j} = index.assume %ki{j}0 [range(%ki{j}0, 0, {HALF - 1})] : index
      %kh{j} = view.load %kc[%ki{j}] : view<{HALF}xf16> -> f16
      %kv{j} = scalar.extf %kh{j} : f16 to f32
      %vh{j} = view.load %vc[%ki{j}] : view<{HALF}xf16> -> f16
      %vv{j} = scalar.extf %vh{j} : f16 to f32""")
    dot = ["      %d0a = scalar.mulf %qk0, %kv0 : f32", "      %d0 = scalar.fmaf %qv0, %vv0, %d0a : f32"]
    for j in range(1, PL):
        dot.append(f"      %d{j}a = scalar.fmaf %qk{j}, %kv{j}, %d{j - 1} : f32")
        dot.append(f"      %d{j} = scalar.fmaf %qv{j}, %vv{j}, %d{j}a : f32")
    upd = []
    for j in range(PL):
        upd.append(f"""      %akx{j} = scalar.mulf %ak{j}_i, %alpha : f32
      %ak{j}_n = scalar.fmaf %beta, %kv{j}, %akx{j} : f32
      %avx{j} = scalar.mulf %av{j}_i, %alpha : f32
      %av{j}_n = scalar.fmaf %beta, %vv{j}, %avx{j} : f32""")
    yields = ", ".join([f"%ak{j}_n" for j in range(PL)] + [f"%av{j}_n" for j in range(PL)] + ["%m_n", "%l_n"])
    res = ", ".join([f"%ak{j}" for j in range(PL)] + [f"%av{j}" for j in range(PL)] + ["%m_f", "%l_f"])
    qloads = []
    for j in range(PL):
        qloads.append(f"""      %qi{j}0 = index.add %lbase, %c{j}x : index
      %qi{j} = index.assume %qi{j}0 [range(%qi{j}0, 0, {HALF - 1})] : index
      %qk{j} = view.load %q_view[%token, %head, %qi{j}] : view<[%tokens]x{QH}x{ROW}xf32> -> f32
      %qvi{j}0 = index.add %qi{j}, %cHALF : index
      %qvi{j} = index.assume %qvi{j}0 [range(%qvi{j}0, {HALF}, {ROW - 1})] : index
      %qv{j} = view.load %q_view[%token, %head, %qvi{j}] : view<[%tokens]x{QH}x{ROW}xf32> -> f32""")
    stores = []
    for j in range(PL):
        stores.append(f"""        %pk{j}0 = index.add %lbase, %c{j}x : index
        %pk{j} = index.assume %pk{j}0 [range(%pk{j}0, 0, {HALF - 1})] : index
        view.store %ak{j}, %pacc_view[%token, %head, %split, %pk{j}] : f32, view<[%tokens]x{QH}x{S}x{LAT}xf32>
        %pvl{j} = index.cmp ult, %pk{j}, %cVLAT : index
        scf.if %pvl{j} {{
          %pv{j}0 = index.add %pk{j}, %cHALF : index
          %pv{j} = index.assume %pv{j}0 [range(%pv{j}0, {HALF}, {LAT - 1})] : index
          view.store %av{j}, %pacc_view[%token, %head, %split, %pv{j}] : f32, view<[%tokens]x{QH}x{S}x{LAT}xf32>
        }}""")
    jconsts = "".join(f"  %c{j}x = index.constant {j} : index\n" for j in range(PL))
    return f"""
// Splits for `visible` keys: about {KEYS_PER_SPLIT} each, at most {S}.
func.def inline @g_mla_split_count(%visible: index) -> (index) {{
  %c1 = index.constant 1 : index
  %cm = index.constant {KEYS_PER_SPLIT - 1} : index
  %ck = index.constant {KEYS_PER_SPLIT} : index
  %cmax = index.constant {S} : index
  %padded = index.add %visible, %cm : index
  %target = index.div %padded, %ck : index
  %capped = index.min %target, %cmax : index
  %count_value = index.max %capped, %c1 : index
  %count = index.assume %count_value [range(%count_value, 1, {S})] : index
  func.return %count : index
}}

// absorbed MLA decode/prefill attention, one (token, split) per workgroup, one query head per wave
kernel.def export("g_mla_attention_split") @g_mla_attention_split(%tokens: index) {{
  %c1 = index.constant 1 : index
  %cS = index.constant {S} : index
  %cl = index.constant {QH * 32} : index
  kernel.launch.config workgroups(%tokens, %c1, %cS) workgroup_size(%cl, %c1, %c1) : index
}} launch(%tokens_arg: index, %layer_arg: index, %context_arg: index, %pool_arg: index, %q: buffer, %info: buffer, %origins: buffer, %arena: buffer, %pacc: buffer, %pml: buffer) {{
{_token_header(jconsts)}  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %split_id = kernel.workgroup.id<z> : index
  %split = index.assume %split_id [range(%split_id, 0, {S - 1})] : index
  %wave_id = kernel.subgroup.id : index
  %head = index.assume %wave_id [range(%wave_id, 0, {QH - 1})] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %cPL = index.constant {PL} : index
  %cHALF = index.constant {HALF} : index
  %cVLAT = index.constant {VLAT} : index
  %lbase0 = index.mul %lane, %cPL : index
  %lbase = index.assume %lbase0 [range(%lbase0, 0, {HALF - PL})] : index
  %neg_big = scalar.constant -3.0e38 : f32
  %scale = scalar.constant {scale} : f32
{_info()}  scf.if %live {{
{_where("    ")}    %end = index.add %position, %c1 : index
    %visible = index.assume %end [range(%end, 1, 262144)] : index
    %s_eff = func.call @g_mla_split_count(%visible) : (index) -> (index)
    %active_split = index.cmp ult, %split, %s_eff : index
    scf.if %active_split {{
      %s_less = index.sub %s_eff, %c1 : index
      %per_padded = index.add %visible, %s_less : index
      %per = index.div %per_padded, %s_eff : index
      %start_raw = index.mul %split, %per : index
      %start = index.min %start_raw, %visible : index
      %stop_raw = index.add %start_raw, %per : index
      %stop = index.min %stop_raw, %visible : index
      %q_view = buffer.view %q[%zero] : buffer -> view<[%tokens]x{QH}x{ROW}xf32>
{chr(10).join(qloads)}
      {res} = scf.for %p = [%start to %stop step %c1]({acc_args}, %m_i = %neg_big : f32, %l_i = %zero_f : f32) -> ({acc_tys}) {{
        %k_off = func.call @g_kv_offset(%origins, %row, %p, %blocks, %k_plane, %pool) : (buffer, index, index, index, index, index) -> (offset)
        %v_off = index.add %k_off, %plane_stride : offset
        %kc = buffer.view %arena[%k_off] : buffer -> view<{HALF}xf16>
        %vc = buffer.view %arena[%v_off] : buffer -> view<{HALF}xf16>
{chr(10).join(loads)}
{chr(10).join(dot)}
        %sraw = kernel.subgroup.reduce<addf> %d{PL - 1} : f32
        %s = scalar.mulf %sraw, %scale : f32
        %m_n = scalar.maxnumf %m_i, %s : f32
        %dm = scalar.subf %m_i, %m_n : f32
        %alpha = scalar.expf<afn> %dm : f32
        %ds = scalar.subf %s, %m_n : f32
        %beta = scalar.expf<afn> %ds : f32
        %la = scalar.mulf %l_i, %alpha : f32
        %l_n = scalar.addf %la, %beta : f32
{chr(10).join(upd)}
        scf.yield {yields} : {acc_tys}
      }}
      %pacc_view = buffer.view %pacc[%zero] : buffer -> view<[%tokens]x{QH}x{S}x{LAT}xf32>
{chr(10).join(stores)}
      %pml_view = buffer.view %pml[%zero] : buffer -> view<[%tokens]x{QH}x{S}x2xf32>
      %lane0 = index.cmp eq, %lane, %c0 : index
      scf.if %lane0 {{
        view.store %m_f, %pml_view[%token, %head, %split, 0] : f32, view<[%tokens]x{QH}x{S}x2xf32>
        view.store %l_f, %pml_view[%token, %head, %split, 1] : f32, view<[%tokens]x{QH}x{S}x2xf32>
      }}
    }}
  }}
  kernel.return
}}
"""


def combine(S=16):
    return f"""
// merge one (token, head)'s splits: out_lat[d] = sum_s acc_s[d] e^(m_s - m*) / sum_s l_s e^(m_s - m*)
kernel.def export("g_mla_attention_combine") @g_mla_attention_combine(%tokens: index) {{
  %c1 = index.constant 1 : index
  %cqh = index.constant {QH} : index
  %cl = index.constant {LAT} : index
  kernel.launch.config workgroups(%tokens, %cqh, %c1) workgroup_size(%cl, %c1, %c1) : index
}} launch(%tokens_arg: index, %info: buffer, %pacc: buffer, %pml: buffer, %out: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %head_id = kernel.workgroup.id<y> : index
  %head = index.assume %head_id [range(%head_id, 0, {QH - 1})] : index
  %d_id = kernel.workitem.id<x> : index
  %d = index.assume %d_id [range(%d_id, 0, {LAT - 1})] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c0_i32 = scalar.constant 0 : i32
  %zero_f = scalar.constant 0.0 : f32
  %neg_big = scalar.constant -3.0e38 : f32
{_info()}  %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x{QH}x{LAT}xf32>
  %val = scf.if %live -> (f32) {{
    %position_bound = scalar.assume %position32 [range(%position32, 0, 262143)] : i32
    %position = index.cast %position_bound : i32 to index
    %end = index.add %position, %c1 : index
    %visible = index.assume %end [range(%end, 1, 262144)] : index
    %s_eff = func.call @g_mla_split_count(%visible) : (index) -> (index)
    %pacc_view = buffer.view %pacc[%zero] : buffer -> view<[%tokens]x{QH}x{S}x{LAT}xf32>
    %pml_view = buffer.view %pml[%zero] : buffer -> view<[%tokens]x{QH}x{S}x2xf32>
    %mstar = scf.for %s = [%c0 to %s_eff step %c1](%mx = %neg_big : f32) -> (f32) {{
      %sb = index.assume %s [range(%s, 0, {S - 1})] : index
      %ms = view.load %pml_view[%token, %head, %sb, 0] : view<[%tokens]x{QH}x{S}x2xf32> -> f32
      %mx2 = scalar.maxnumf %mx, %ms : f32
      scf.yield %mx2 : f32
    }}
    %num, %den = scf.for %s2 = [%c0 to %s_eff step %c1](%nu = %zero_f : f32, %de = %zero_f : f32) -> (f32, f32) {{
      %sb2 = index.assume %s2 [range(%s2, 0, {S - 1})] : index
      %ms2 = view.load %pml_view[%token, %head, %sb2, 0] : view<[%tokens]x{QH}x{S}x2xf32> -> f32
      %ls2 = view.load %pml_view[%token, %head, %sb2, 1] : view<[%tokens]x{QH}x{S}x2xf32> -> f32
      %as2 = view.load %pacc_view[%token, %head, %sb2, %d] : view<[%tokens]x{QH}x{S}x{LAT}xf32> -> f32
      %dm2 = scalar.subf %ms2, %mstar : f32
      %w2 = scalar.expf<afn> %dm2 : f32
      %nu2 = scalar.fmaf %as2, %w2, %nu : f32
      %de2 = scalar.fmaf %ls2, %w2, %de : f32
      scf.yield %nu2, %de2 : f32, f32
    }}
    %o = scalar.divf %num, %den : f32
    scf.yield %o : f32
  }} else {{
    scf.yield %zero_f : f32
  }}
  view.store %val, %out_view[%token, %head, %d] : f32, view<[%tokens]x{QH}x{LAT}xf32>
  kernel.return
}}
"""


def kernels(S=16, scale=1.0 / 16.0, with_kv_offset=False):
    return "\n".join(([kv_offset_func()] if with_kv_offset else []) + [store(), split(S, scale), combine(S)])


if __name__ == "__main__":   # standalone module for tests: python gen_mla.py > mla_paged.loom
    print(kernels(with_kv_offset=True))

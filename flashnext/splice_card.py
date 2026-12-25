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
# splice_card.py <pinned card dir (loom-fun/unsloth-Qwen3.8-Flash-Next-loom @ d847c21b)> <format_map.json> <out dir>
#
# Re-targets the loom-fun Flash-Next card (built for unsloth's UD-Q4_K_XL) to another unsloth quant of the same model,
# here UD-IQ3_XXS (engine#679), by rewriting the pinned card's own programs at build time. No loom-fun code is copied
# into this repository: the out dir is built from the pinned card plus our generated kernels (gen/*.loom).
#
# Edits so far (first form: every new format at every token count through the proven decode-shaped kernels):
#   1. dispatch/experts.loom: the card's hard-coded layer -> format tests become the file's own map. Every layer but
#      the MTP layer (48) launches our direct kernels with the router ids (never the bucket task table). The MTP layer
#      keeps the card's Q8_0 gate/up + Q8_0 down code verbatim (its experts come from the separate Q8_0 drafter).
#   2. weights.loom: the prepare policy repacks only layer 2's GDN projections (Q8_0 in our file).
#   3. dispatch/projection.loom: attn_gate and ssm_out use the Q6_K dense template (card_dense.loom), except layer 2.
#   5. qsa_attention.loom: attn_k, attn_v, attn_q, attn_output use the Q6_K dense template (all QSA layers are Q6_K).
#   4. dispatch/projection.loom: attn_qkv fuses only on layer 2; the Q6_K layers project with the Q6_K template.
#   6. dispatch/experts.loom: the shared gate/up use fn_shared_gate_up_q6k except on layer 2 (shared down stays Q8_0).
#   7. kernel/embedding.loom: the template's Q8_0 row decode becomes Q6_K (stride 2100); every token_embd / output
#      byte view is re-sized for Q6_K (675430400 -> 521472000).
#   8. head.loom: @flash_next_vocabulary's batched Q8 dot becomes fn_q6_k_batch_partial; kernel/draft_vocab.loom: the
#      MTP draft heads' Q8 dots (common: batched, rare: one token) become Q6_K ones (output.weight is Q6_K).
#   9. model.json: our production modules (program/fn/, test kernels stripped) join the card's libraries.
#  10. model.json / model.json.lock / llm_config.json: our four UD-IQ3_XXS shards (unsloth @ f5d175de) in place of the
#      card's UD-Q4_K_XL ones; the variant is renamed ud-iq3-xxs-vision-mtp; drafter and projector unchanged.
#  11. kernel/expert_matrix.loom: our five formats in the card's expert GEMM (see edit_expert_matrix).
#  13. dispatch/experts.loom: at >= 256 tokens our layers launch expert_matrix with our codes on 64-row records.
#  12. model.json presets: weights_bytes for our file, and a 'bringup' preset (1 row x 32k) for registration.
# Still to come: registration on the box.
import json
import os
import re
import shutil
import sys

MTP_LAYER = 48
GATE_UP = {  # format -> (kernel, view)
    'IQ2_S': ('expert_gate_up_iq2s', 'view<512x640x10x82xi8>'),
    'IQ3_XXS': ('expert_gate_up_iq3xxs', 'view<512x640x10x98xi8>'),
    'IQ4_XS': ('expert_gate_up_iq4xs', 'view<512x640x10x136xi8>'),
}
DOWN = {
    'IQ4_NL': ('expert_down_iq4nl', 'view<512x2560x20x18xi8>'),
    'Q2_0': ('expert_down_q2_0', 'view<512x2560x10x18xi8>'),
}


def cut(text, start_marker, end_marker):
    a = text.index(start_marker)
    b = text.index(end_marker, a)
    return text[:a], text[a:b], text[b:]


def layer_set(name, layers):
    """SSA for 'layer is one of layers' as an OR chain of compares; returns (lines, value)."""
    lines, terms = [], []
    for n in sorted(layers):
        lines.append(f'    %{name}_c{n} = index.constant {n} : index')
        lines.append(f'    %{name}_is{n} = index.cmp eq, %layer, %{name}_c{n} : index')
        terms.append(f'%{name}_is{n}')
    acc = terms[0]
    for i, t in enumerate(terms[1:]):
        lines.append(f'    %{name}_or{i} = scalar.ori {acc}, {t} : i1')
        acc = f'%{name}_or{i}'
    return lines, acc


def dispatch_chain(prefix, groups, default, launch):
    """nested scf.if over format groups (format -> layer set); default format last."""
    out = []
    depth = 0
    for fmt, layers in groups:
        lines, cond = layer_set(f'{prefix}_{fmt.lower()}', layers)
        out += ['  ' * depth + l for l in lines]
        out.append('  ' * depth + f'    scf.if {cond} {{')
        out += ['  ' * depth + l for l in launch(fmt)]
        out.append('  ' * depth + '    } else {')
        depth += 1
    out += ['  ' * depth + l for l in launch(default)]
    for d in range(depth, 0, -1):
        out.append('  ' * (d - 1) + '    }')
    return out


def edit_experts(path, fmap):
    text = open(path).read()
    layers = {int(k): v for k, v in fmap['layers'].items() if int(k) != MTP_LAYER}
    gate_fmt = {n: v['ffn_gate_exps'] for n, v in layers.items()}
    assert all(v['ffn_up_exps'] == gate_fmt[n] for n, v in layers.items()), 'gate and up formats differ in a layer'
    down_fmt = {n: v['ffn_down_exps'] for n, v in layers.items()}
    unknown = (set(gate_fmt.values()) - set(GATE_UP)) | (set(down_fmt.values()) - set(DOWN))
    if unknown:
        raise SystemExit(f'no kernel for format(s) {sorted(unknown)}')

    rows_line = '  %record_rows = scf.select %matrix, %matrix_rows, %c4 : index\n'
    if text.count(rows_line) != 1:
        raise SystemExit('experts.loom: record rows line not found exactly once')
    text = text.replace(rows_line,
                        f'  %fn_rows_mtp = index.constant {MTP_LAYER} : index\n'
                        '  %fn_rows_is_mtp = index.cmp eq, %layer, %fn_rows_mtp : index\n'
                        '  %fn_rows64 = index.constant 64 : index\n'
                        '  %fn_layer_rows = scf.select %fn_rows_is_mtp, %matrix_rows, %fn_rows64 : index\n'
                        '  %record_rows = scf.select %matrix, %fn_layer_rows, %c4 : index\n', 1)
    head, region, tail = cut(text, '  %q5_encoding = index.cmp eq, %layer, %c2 : index\n',
                             '  %shared_gate_weight = command.parameter')
    # the card's MTP-layer code, kept verbatim: its Q8_0 gate/up branch and its Q8_0 down branch
    q8_gate_up = region[region.index('  scf.if %q8_gate_up {\n') + len('  scf.if %q8_gate_up {\n'):
                        region.index('  } else {\n    scf.if %q5_encoding {')]
    q8_down = region[region.index('  scf.if %q8_down {\n') + len('  scf.if %q8_down {\n'):
                     region.index('  } else {\n    %down_weight = command.parameter %parameters, "blk.{}.ffn_down_exps.weight"[%layer] : view<512x2560x20x24xi8>')]

    def by_count(fmts):
        counts = {}
        for f in fmts.values():
            counts[f] = counts.get(f, 0) + 1
        default = max(counts, key=counts.get)
        groups = [(f, [n for n, g in fmts.items() if g == f]) for f in sorted(counts) if f != default]
        return groups, default

    def gate_launch(fmt):
        kernel, view = GATE_UP[fmt]
        return [f'      %gate_weight_{fmt.lower()} = command.parameter %parameters, "blk.{{}}.ffn_gate_exps.weight"[%layer] : {view}',
                f'      %up_weight_{fmt.lower()} = command.parameter %parameters, "blk.{{}}.ffn_up_exps.weight"[%layer] : {view}',
                f'      scf.if %matrix {{',
                f'        %fn_gcode_{fmt.lower()} = index.constant {FN_GEMM[fmt][0]} : index',
                f'        kernel.launch @expert_matrix[%neural_enabled](%c0, %fn_gcode_{fmt.lower()}, %record_rows, %input, %routing, %gate_weight_{fmt.lower()}, %up_weight_{fmt.lower()}, %hidden) : [i1](index, index, index, buffer, buffer, {view}, {view}, buffer)',
                '      } else {',
                f'        kernel.launch @{kernel}[%neural_enabled](%span, %input, %ids, %gate_weight_{fmt.lower()}, %up_weight_{fmt.lower()}, %hidden) : [i1](buffer, buffer, buffer, {view}, {view}, buffer)',
                '      }']

    def down_launch(fmt):
        kernel, view = DOWN[fmt]
        return [f'      %down_weight_{fmt.lower()} = command.parameter %parameters, "blk.{{}}.ffn_down_exps.weight"[%layer] : {view}',
                f'      scf.if %matrix {{',
                f'        %fn_dcode_{fmt.lower()} = index.constant {FN_GEMM[fmt][0]} : index',
                f'        kernel.launch @expert_matrix[%neural_enabled](%c1, %fn_dcode_{fmt.lower()}, %record_rows, %hidden, %routing, %down_weight_{fmt.lower()}, %down_weight_{fmt.lower()}, %down) : [i1](index, index, index, buffer, buffer, {view}, {view}, buffer)',
                '      } else {',
                f'        kernel.launch @{kernel}[%neural_enabled](%span, %hidden, %ids, %down_weight_{fmt.lower()}, %down) : [i1](buffer, buffer, buffer, {view}, buffer)',
                '      }']

    g_groups, g_default = by_count(gate_fmt)
    d_groups, d_default = by_count(down_fmt)
    new = ['  // cl-i679 (engine#679): the file\'s own layer -> format map (format_map.json), not the card\'s tests.',
           '  // Every layer but the MTP layer runs our direct kernels on the router ids at every token count.',
           f'  %mtp_layer = index.constant {MTP_LAYER} : index',
           '  %is_mtp = index.cmp eq, %layer, %mtp_layer : index',
           '  scf.if %is_mtp {']
    new += ['  ' + l if l.strip() else l for l in q8_gate_up.rstrip('\n').split('\n')]
    new += ['  ' + l if l.strip() else l for l in q8_down.rstrip('\n').split('\n')]
    new.append('  } else {')
    new += dispatch_chain('gu', g_groups, g_default, gate_launch)
    new += dispatch_chain('dn', d_groups, d_default, down_launch)
    new.append('  }')
    decls = ''.join(
        f'kernel.decl @{k}(%neural_enabled: i1) launch(%span_arg: buffer, %input_arg: buffer, %ids_arg: buffer, '
        f'%gate_weight_arg: buffer, %up_weight_arg: buffer, %output_arg: buffer)\n\n' for k, _ in GATE_UP.values())
    decls += ''.join(
        f'kernel.decl @{k}(%neural_enabled: i1) launch(%span_arg: buffer, %input_arg: buffer, %ids_arg: buffer, '
        f'%weight_arg: buffer, %output_arg: buffer)\n\n' for k, _ in DOWN.values())
    first_decl = head.index('kernel.decl ')
    head = head[:first_decl] + decls + head[first_decl:]
    open(path, 'w').write(head + '\n'.join(new) + '\n' + tail)
    return g_groups, g_default, d_groups, d_default


Q6K_TEMPLATE_DECL = ('template.decl @fn.project_dense_q6k(%workload_count: index, %inputs: index, %outputs: index, '
                     '%records: index, %span: buffer, %input: buffer, %weight: view<[%outputs]x[%records]x210xi8>, '
                     '%output: buffer)\n\n')
APPLY = re.compile(r'  template\.apply<@flash_next\.project_dense_q8>\((%\w+), (%\w+), (%\w+), (%\w+), (%\w+), (%\w+), (%\w+), '
                   r'(%\w+), (%\w+)\) : .*\n')


def q6k_site(text, prefix, inputs, layer2=None):
    """Re-point one @flash_next.project_dense_q8 site whose weight is %<prefix>_weight to the Q6_K template. With
    layer2 = an i1 SSA (e.g. 'layer == 2', or the MTP predictor test), that case keeps the card's original lines (its
    tensors stay Q8_0)."""
    bind = re.search(r'  %' + prefix + r'_weight = command\.parameter %parameters, ("[^"]+")(\[%layer\])? : '
                     r'view<(\d+)x(\d+)x34xi8>\n', text)
    if not bind:
        raise SystemExit(f'{prefix}: binding not found')
    name, sub, rows, blocks = bind.group(1), bind.group(2) or '', int(bind.group(3)), int(bind.group(4))
    assert blocks * 32 == inputs, (prefix, blocks, inputs)
    records = inputs // 256
    start = text.index(f'  %{prefix}_weight_block_size = index.constant 32 : index\n')
    m = APPLY.search(text, start)
    if not m or f'%{prefix}_weight_shaped' != m.group(8):
        raise SystemExit(f'{prefix}: template.apply not found after its block size')
    _, wc, inp, out, _, span, src, _, dst = m.groups()
    q6_view = f'view<{rows}x{records}x210xi8>'
    shaped = f'view<[{out}]x[%{prefix}_weight_records]x210xi8>'
    q6 = (f'  %{prefix}_weight = command.parameter %parameters, {name}{sub} : {q6_view}\n'
          f'  %{prefix}_weight_records = index.constant {records} : index\n'
          f'  %{prefix}_weight_shaped = view.refine %{prefix}_weight : {q6_view} -> {shaped}\n'
          f'  template.apply<@fn.project_dense_q6k>({wc}, {inp}, {out}, %{prefix}_weight_records, {span}, {src}, '
          f'%{prefix}_weight_shaped, {dst}) : (index, index, index, index, buffer, buffer, {shaped}, buffer)\n')
    original = bind.group(0) + text[start:m.end()]
    if layer2:
        ind = lambda block: ''.join('  ' + l for l in block.splitlines(True))
        repl = f'  scf.if {layer2} {{\n' + ind(original) + '  } else {\n' + ind(q6) + '  }\n'
    else:
        repl = q6
    text = text[:start] + repl + text[m.end():]
    return text.replace(bind.group(0), '', 1)


def add_decl(text, decl):
    if decl in text:
        return text
    at = min(i for i in (text.find('template.decl'), text.find('kernel.decl'), text.find('func.decl')) if i >= 0)
    return text[:at] + decl + text[at:]


def edit_weights_policy(path):
    """Prepare (repack into Q8 channel4 planes) only layer 2's attn_qkv and attn_gate: those two are Q8_0 in our file.
    Every other GDN projection is Q6_K and is read raw, ssm_out included in ALL layers (layer 2 too): left selected,
    blk.2.ssm_out (Q6_K, 12.9 MB) was prepared as a 6144x2560 Q8_0 tensor (16.7 MB), reading 3.8 MB past it and
    handing the Q6_K consumer Q8 planes (engine#3482: NaN from layer 2 on -> router ids > 511 -> expert page faults)."""
    text = open(path).read()
    for old, new in (('  %prefix = buffer.constant utf8("blk.") : buffer\n',
                      '  %prefix = buffer.constant utf8("blk.2.") : buffer\n'),
                     ('    %selected = scalar.andi %is_block, %gdn_projection : i1\n',
                      '    %selected = scalar.andi %is_block, %input_projection : i1\n')):
        if text.count(old) != 1:
            raise SystemExit(f'weights.loom: expected one {old.strip()!r}')
        text = text.replace(old, new, 1)
    open(path, 'w').write(text)


def edit_projection(path):
    text = open(path).read()
    head = '  %value_width = index.constant 6144 : index\n'
    text = text.replace(head, head + '  %fn_layer2 = index.constant 2 : index\n'
                        '  %fn_is_layer2 = index.cmp eq, %layer, %fn_layer2 : index\n', 1)
    text = q6k_site(text, 'z', 2560, '%fn_is_layer2')
    text = q6k_site(text, 'output', 6144)   # ssm_out: Q6_K in ALL 36 layers, layer 2 included (engine#3482 failure 1)
    text = edit_qkv(text)
    open(path, 'w').write(add_decl(text, Q6K_TEMPLATE_DECL))


def edit_qkv(text):
    """attn_qkv: fusion (which reads the prepared Q8 planes) only on layer 2; the Q6_K layers project into the same bf16
    qkv buffer with the Q6_K dense template, then run the card's unchanged non-fused gdn_state."""
    old_fuse = '  %use_fusion = index.cmp uge, %tokens, %fused_threshold : index\n'
    if old_fuse not in text:
        raise SystemExit('projection.loom: fusion test not found')
    text = text.replace(old_fuse, '  %fn_large_epoch = index.cmp uge, %tokens, %fused_threshold : index\n'
                        '  %use_fusion = scalar.andi %fn_large_epoch, %fn_is_layer2 : i1\n', 1)
    m = re.search(r'    %qkv_weight = command\.parameter %parameters, "blk\.\{\}\.attn_qkv\.weight"\[%layer\] : '
                  r'view<10240x80x34xi8>\n    kernel\.launch @flash_next_project_qkv\[%conv_width\]\(%conv_width, %span, '
                  r'%input, %qkv_weight, %qkv\) : .*\n', text)
    if not m:
        raise SystemExit('projection.loom: project_qkv launch not found')
    q6_view = 'view<10240x10x210xi8>'
    shaped = 'view<[%conv_width]x[%fn_qkv_records]x210xi8>'
    repl = ('    scf.if %fn_is_layer2 {\n' + ''.join('  ' + l for l in m.group(0).splitlines(True)) + '    } else {\n'
            f'      %fn_qkv_weight = command.parameter %parameters, "blk.{{}}.attn_qkv.weight"[%layer] : {q6_view}\n'
            '      %fn_qkv_records = index.constant 10 : index\n'
            f'      %fn_qkv_shaped = view.refine %fn_qkv_weight : {q6_view} -> {shaped}\n'
            '      template.apply<@fn.project_dense_q6k>(%workload_count, %hidden, %conv_width, %fn_qkv_records, %span, '
            f'%input, %fn_qkv_shaped, %qkv) : (index, index, index, index, buffer, buffer, {shaped}, buffer)\n'
            '    }\n')
    return text[:m.start()] + repl + text[m.end():]


def edit_shared(text):
    """The shared expert's gate/up are Q6_K except on layer 2: that layer keeps the card's bindings and its
    shared_matrix / shared_gate_up choice; the others launch fn_shared_gate_up_q6k. The shared down stays Q8_0."""
    gate = '  %shared_gate_weight = command.parameter %parameters, "blk.{}.ffn_gate_shexp.weight"[%layer] : view<640x80x34xi8>\n'
    up = '  %shared_up_weight = command.parameter %parameters, "blk.{}.ffn_up_shexp.weight"[%layer] : view<640x80x34xi8>\n'
    for line in (gate, up):                     # the top-level bindings move into the layer-2 branch
        if text.count(line) != 1:
            raise SystemExit('experts.loom: shared binding not found exactly once')
        text = text.replace(line, '', 1)
    start = text.index('  scf.if %shared_matrix {\n')
    end = text.index('  }\n', text.index('  } else {\n', start) + 1) + len('  }\n')
    original = gate + up + text[start:end]
    q6 = 'view<640x10x210xi8>'
    repl = ('  %fn_shared_layer2 = index.constant 2 : index\n'
            '  %fn_shared_is_layer2 = index.cmp eq, %layer, %fn_shared_layer2 : index\n'
            '  scf.if %fn_shared_is_layer2 {\n' + ''.join('  ' + l for l in original.splitlines(True)) + '  } else {\n'
            f'    %fn_shared_gate = command.parameter %parameters, "blk.{{}}.ffn_gate_shexp.weight"[%layer] : {q6}\n'
            f'    %fn_shared_up = command.parameter %parameters, "blk.{{}}.ffn_up_shexp.weight"[%layer] : {q6}\n'
            '    kernel.launch @fn_shared_gate_up_q6k[%neural_enabled](%span, %input, %fn_shared_gate, %fn_shared_up, '
            f'%shared_hidden) : [i1](buffer, buffer, {q6}, {q6}, buffer)\n'
            '  }\n')
    text = text[:start] + repl + text[end:]
    decl = ('kernel.decl @fn_shared_gate_up_q6k(%neural_enabled: i1) launch(%span_arg: buffer, %input_arg: buffer, '
            '%gate_weight_arg: buffer, %up_weight_arg: buffer, %output_arg: buffer)\n\n')
    return add_decl(text, decl)

Q6K_EMBEDDING_DECODE = """        %fn_c4 = index.constant 4 : index
        %fn_c16 = index.constant 16 : index
        %fn_c32 = index.constant 32 : index
        %fn_c256 = index.constant 256 : index
        %fn_value = index.mul %word, %fn_c4 : index
        %fn_record = index.div %fn_value, %fn_c256 : index
        %fn_within = index.rem %fn_value, %fn_c256 : index
        %fn_chunk = index.div %fn_within, %fn_c32 : index
        %fn_offset = index.rem %fn_value, %fn_c32 : index
        %fn_operands, %fn_s0, %fn_s1 = func.call @fn_q6_k_load_operands(%weight_buffer, %row, %fn_record, %fn_chunk) : (buffer, offset, index, index) -> (vector<32xbf16>, f32, f32)
        %fn_four = vector.slice %fn_operands[%fn_offset] : vector<32xbf16> -> vector<4xbf16>
        %fn_values = vector.extf %fn_four : vector<4xbf16> to vector<4xf32>
        %fn_second = index.cmp uge, %fn_offset, %fn_c16 : index
        %fn_scale = scf.select %fn_second, %fn_s1, %fn_s0 : f32
        %fn_scales = vector.splat %fn_scale : vector<4xf32>
        %expanded = vector.mulf %fn_values, %fn_scales : vector<4xf32>
        scf.yield %expanded : vector<4xf32>
"""


def edit_embedding(path):
    """token_embd is Q6_K in our file: the card's embedding template keeps its remap / image-feature logic; only the
    Q8_0 row decode becomes a Q6_K one (row stride 2100 = 10 records x 210). Decoding a 32-value chunk for 4 values is
    8x more decode than needed, once per token: fine for the first form."""
    text = open(path).read()
    old_row = '    %row_bytes = index.constant 2720 : offset\n'
    a = text.index('        %block = index.div %word, %c8 : index\n')
    b = text.index('        scf.yield %expanded : vector<4xf32>\n', a) + len('        scf.yield %expanded : vector<4xf32>\n')
    if text.count(old_row) != 1:
        raise SystemExit('embedding.loom: row stride not found exactly once')
    text = text[:a] + Q6K_EMBEDDING_DECODE + text[b:]
    text = text.replace(old_row, '    %row_bytes = index.constant 2100 : offset\n', 1)
    decl = ('func.decl @fn_q6_k_load_operands(%weight: buffer, %row_origin: offset, %block: index, %chunk: index) -> '
            '(vector<32xbf16>, f32, f32)\n\n')
    return add_decl(text, decl)


def edit_vocab_extents(paths):
    """token_embd / output are bound as raw byte views sized for Q8_0 (675430400); ours are Q6_K (521472000)."""
    n = 0
    for path in paths:
        text = open(path).read()
        k = text.count('view<675430400xi8>')
        n += k
        open(path, 'w').write(text.replace('view<675430400xi8>', 'view<521472000xi8>'))
    return n


def edit_vocabulary(path):
    """output.weight is Q6_K in our file: inside @flash_next_vocabulary only, the card's batched Q8 dot becomes our
    fn_q6_k_batch_partial (same signature, proven on gfx1151). flash_next_head_down (hyper-connection head, Q8_0 in
    our file too) is left alone."""
    text = open(path).read()
    a = text.index('kernel.def target(@flash_next_head_wave32) @flash_next_vocabulary()')
    b = text.index('  kernel.return\n}\n', a)
    body = text[a:b]
    if body.count('func.call @flash_next_q8_batch_partial(') != 1:
        raise SystemExit('head.loom: the vocabulary kernel does not call the batched Q8 dot exactly once')
    body = body.replace('func.call @flash_next_q8_batch_partial(', 'func.call @fn_q6_k_batch_partial(', 1)
    text = text[:a] + body + text[b:]
    decl = ('func.decl @fn_q6_k_batch_partial(%width: index, %group_size: index, %batch_size: index, %first: index, '
            '%end: index, %row: index, %lane: index, %stride: index, %input: buffer, %weight: buffer) -> '
            '(vector<[%group_size]xf32>)\n\n')
    return add_decl(text, decl)


def edit_draft_heads(path):
    """The MTP draft heads read output.weight too, and it is Q6_K in our file: their Q8 dots become Q6_K ones. Left as
    Q8_0 they used the 2720-byte Q8 row stride on the 521472000-byte Q6_K view: any vocabulary row past ~191k read past
    the tensor (engine#3482 review of the splice). common head: the batched dot, same signature. rare head: the
    one-token dot becomes a one-token batch (first = token, end = token + 1), whose single lane partial is extracted."""
    text = open(path).read()
    a = text.index('kernel.def target(@flash_next_draft_wave32) @flash_next_draft_common_head(')
    b = text.index('  kernel.return\n}\n', a)
    body = text[a:b]
    if body.count('func.call @flash_next_q8_batch_partial(') != 1:
        raise SystemExit('draft_vocab.loom: the common head does not call the batched Q8 dot exactly once')
    text = text[:a] + body.replace('func.call @flash_next_q8_batch_partial(', 'func.call @fn_q6_k_batch_partial(', 1) + text[b:]
    a = text.index('kernel.def target(@flash_next_draft_wave32) @flash_next_draft_rare_head(')
    b = text.index('  kernel.return\n}\n', a)
    body = text[a:b]
    old = ('        %part = func.call @flash_next_q8_partial(%width, %token, %id, %lane, %stride, %input, %weight) : '
           '(index, index, index, index, index, buffer, buffer) -> (f32)\n')
    if body.count(old) != 1:
        raise SystemExit('draft_vocab.loom: the rare head\'s Q8 dot not found exactly once')
    new = ('        %fn_one = index.constant 1 : index\n'
           '        %fn_zero = index.constant 0 : index\n'
           '        %fn_end = index.add %token, %fn_one : index\n'
           '        %fn_parts = func.call @fn_q6_k_batch_partial(%width, %fn_one, %fn_one, %token, %fn_end, %id, %lane, '
           '%stride, %input, %weight) : (index, index, index, index, index, index, index, index, buffer, buffer) -> '
           '(vector<[%fn_one]xf32>)\n'
           '        %part = vector.extract %fn_parts[%fn_zero] : vector<[%fn_one]xf32> -> f32\n')
    text = text[:a] + body.replace(old, new, 1) + text[b:]
    decl = ('func.decl @fn_q6_k_batch_partial(%width: index, %group_size: index, %batch_size: index, %first: index, '
            '%end: index, %row: index, %lane: index, %stride: index, %input: buffer, %weight: buffer) -> '
            '(vector<[%group_size]xf32>)\n\n')
    open(path, 'w').write(add_decl(text, decl))


OUR_MODULES = [  # (source in this directory, name in the card's program/fn/)
    ('gen/kquant_lanes.loom', 'kquant_lanes.loom'),
    ('q6_k.loom', 'q6_k.loom'),
    ('experts_iq.loom', 'experts_iq.loom'),
    ('experts_down.loom', 'experts_down.loom'),
    ('card_dense.loom', 'card_dense.loom'),
    ('gen/card_experts.loom', 'card_experts.loom'),
]
TEST_TARGET = re.compile(r'^amdgpu\.target<[^>]+> @fn_\w*_test_wave32 .*$', re.M)


def add_our_modules(out):
    """Copy our production modules into program/fn/ (test kernels stripped: everything from a *_test_wave32 target on)
    and list them as libraries in model.json."""
    here = os.path.dirname(os.path.abspath(__file__))
    dst = os.path.join(out, 'program', 'fn')
    os.makedirs(dst, exist_ok=True)
    for src, name in OUR_MODULES:
        text = open(os.path.join(here, src)).read()
        m = TEST_TARGET.search(text)
        if m:
            text = text[:m.start()].rstrip('\n') + '\n'
        open(os.path.join(dst, name), 'w').write(text)
    mj = os.path.join(out, 'model.json')
    card = json.load(open(mj))
    for program_set in card['programs'].values():       # 'source' and 'vision-source' each list their libraries
        libs = program_set.get('libraries')
        if libs is None:
            continue
        for _, name in OUR_MODULES:
            path = f'program/fn/{name}'
            if path not in libs:
                libs.append(path)
    json.dump(card, open(mj, 'w'), indent=1)
    open(mj, 'a').write('\n')
    return [f'program/fn/{n}' for _, n in OUR_MODULES]


# Our checkpoint: unsloth/Qwen3.8-Flash-Next-GGUF @ f5d175de (the repo's head after unsloth split UD-IQ3_XXS into four
# shards; at the card's own pin 766911a6 the UD-IQ3_XXS file was three different shards). Same 1,224 tensor names as the
# card's UD-Q4_K_XL @ 766911a6 (header comparison). Sizes from the HF API, sha256 = the box's SHA256SUMS = the LFS oids.
OUR_ORIGIN = ('quantized_iq3xxs', 'unsloth/Qwen3.8-Flash-Next-GGUF', 'f5d175de2cf7f720d45d6064019a81fcf056e986')
OUR_SHARDS = [
    ('Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf', 10946618, '9d5644b371ffac921427c8021cc7242dab8e3ba37d7b48d1e79fe3770fbf9915'),
    ('Qwen3.8-Flash-Next-UD-IQ3_XXS-00002-of-00004.gguf', 49946027488, 'aacaff3bdb9032c2c3be428167930809735f65d3cfb204eba07d85e421e7ddf4'),
    ('Qwen3.8-Flash-Next-UD-IQ3_XXS-00003-of-00004.gguf', 4869325888, 'ef8f14e790ab471b363f146d5e8664eefbaf03e5776f317a1fb96a2bc7707b07'),
    ('Qwen3.8-Flash-Next-UD-IQ3_XXS-00004-of-00004.gguf', 28800138432, '5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36'),
]
OLD_VARIANT, NEW_VARIANT = 'ud-q4-k-xl-vision-mtp', 'ud-iq3-xxs-vision-mtp'


def edit_files_and_lock(out):
    """The variant's four model shards become ours (new origin, sizes, sha256); the MTP drafter and the image projector
    stay the card's pinned files. The variant is renamed everywhere it is referenced."""
    name, repo, rev = OUR_ORIGIN
    mj = os.path.join(out, 'model.json')
    card = json.load(open(mj))
    card['origins'][name] = {'kind': 'hf', 'repository': repo, 'revision': rev}
    variant = card['variants'].pop(OLD_VARIANT)
    model = variant['services']['vision-chat']['parameters']['model']
    model['files'] = [{'path': f'parameter/{f}', 'origin': f'@{name}/UD-IQ3_XXS/{f}', 'format': 'gguf'}
                      for f, _, _ in OUR_SHARDS]
    variant['description'] = ('Four ordered UD-IQ3_XXS text shards (unsloth @ f5d175de, re-targeted by cl-i679 for '
                              'engine#679) plus the card\'s Q8_0 MTP checkpoint and BF16 image projector. '
                              'Reads per_layer_token_embd.weight rows on demand (parameters.gather).')
    card['variants'][NEW_VARIANT] = variant
    text = json.dumps(card, indent=1).replace(f'"{OLD_VARIANT}"', f'"{NEW_VARIANT}"')
    open(mj, 'w').write(text + '\n')

    lk = os.path.join(out, 'model.json.lock')
    lock = json.load(open(lk))
    lock['origins'][name] = {'requested': {'kind': 'hf', 'repository': repo, 'revision': rev}, 'resolved': {'revision': rev}}
    lock['files'] = [f for f in lock['files'] if 'UD-Q4_K_XL' not in f['origin']]
    lock['files'] += [{'origin': f'@{name}/UD-IQ3_XXS/{f}', 'size': size, 'sha256': sha} for f, size, sha in OUR_SHARDS]
    json.dump(lock, open(lk, 'w'), indent=2)
    open(lk, 'a').write('\n')

    lc = os.path.join(out, 'llm_config.json')
    cfg = json.load(open(lc))
    cfg['gguf'] = OUR_SHARDS[0][0]
    open(lc, 'w').write(json.dumps(cfg, indent=1).replace(f'"{OLD_VARIANT}"', f'"{NEW_VARIANT}"') + '\n')


# The card's UD-Q4_K_XL text shards (unsloth @ 766911a6, sizes from its lock): shard 4 is the per_layer_token_embd table
# alone (28,800,138,432 B in both files), read on demand, so it is not resident in either.
CARD_SHARDS = [10946624, 49859583136, 32803030176, 28800138432]
PLE_SHARD = 28800138432


def edit_presets(out):
    """weights_bytes re-derived for our file (the card's value minus the difference in resident text shards), and a
    'bringup' preset: 1 row x 32k context, the same programs and drafting, for registration and short gates."""
    mj = os.path.join(out, 'model.json')
    card = json.load(open(mj))
    card_resident = sum(CARD_SHARDS) - PLE_SHARD
    ours_resident = sum(size for _, size, _ in OUR_SHARDS) - PLE_SHARD
    for preset in card['presets'].values():
        mem = preset.get('memory', {})
        if 'weights_bytes' in mem:
            mem['weights_bytes'] = mem['weights_bytes'] - (card_resident - ours_resident)
    base = json.loads(json.dumps(card['presets']['vision-mtp']))
    base['execution'].update({'rows': 1, 'context_capacity': 32768, 'checkpoint_capacity': 1})
    card['presets']['bringup'] = base
    json.dump(card, open(mj, 'w'), indent=1)
    open(mj, 'a').write('\n')
    return card['presets']['vision-mtp']['memory']['weights_bytes']


# Our expert format codes in the card's expert GEMM (the card's own are 0..3): gate/up 10 IQ2_S, 11 IQ3_XXS, 12 IQ4_XS;
# down 13 IQ4_NL, 14 Q2_0. Row bytes: gate/up rows are 2560 wide, down rows 640.
FN_GEMM = {'IQ2_S': (10, 820), 'IQ3_XXS': (11, 980), 'IQ4_XS': (12, 1360), 'IQ4_NL': (13, 360), 'Q2_0': (14, 180)}

OURS_AFFINE = """  %fn_c10 = index.constant 10 : index
  %fn_c11 = index.constant 11 : index
  %fn_c12 = index.constant 12 : index
  %fn_c13 = index.constant 13 : index
  %fn_ours = index.cmp uge, %fn_format, %fn_c10 : index
  %codes, %scale, %bias = scf.if %fn_ours -> (vector<16xi8>, f32, f32) {
    %fn_is_iq2s = index.cmp eq, %fn_format, %fn_c10 : index
    %fn_is_iq3 = index.cmp eq, %fn_format, %fn_c11 : index
    %fn_is_grid = scalar.ori %fn_is_iq2s, %fn_is_iq3 : i1
    %c, %sc, %b = scf.if %fn_is_grid -> (vector<16xi8>, f32, f32) {
      %c1, %s1, %b1 = func.call @fn_iq_chunk16(%fn_is_iq2s, %grid, %weight, %row_origin, %block32, %half) : (i1, buffer, buffer, offset, index, index) -> (vector<16xi8>, f32, f32)
      scf.yield %c1, %s1, %b1 : vector<16xi8>, f32, f32
    } else {
      %fn_is_xs = index.cmp eq, %fn_format, %fn_c12 : index
      %c2, %s2, %b2 = scf.if %fn_is_xs -> (vector<16xi8>, f32, f32) {
        %c3, %s3, %b3 = func.call @fn_iq4xs_chunk16(%weight, %row_origin, %block32, %half) : (buffer, offset, index, index) -> (vector<16xi8>, f32, f32)
        scf.yield %c3, %s3, %b3 : vector<16xi8>, f32, f32
      } else {
        %fn_is_nl = index.cmp eq, %fn_format, %fn_c13 : index
        %c4, %s4, %b4 = scf.if %fn_is_nl -> (vector<16xi8>, f32, f32) {
          %c5, %s5, %b5 = func.call @fn_iq4nl_chunk16(%weight, %row_origin, %block32, %half) : (buffer, offset, index, index) -> (vector<16xi8>, f32, f32)
          scf.yield %c5, %s5, %b5 : vector<16xi8>, f32, f32
        } else {
          %c6, %s6, %b6 = func.call @fn_q2_0_chunk16(%weight, %row_origin, %block32, %half) : (buffer, offset, index, index) -> (vector<16xi8>, f32, f32)
          scf.yield %c6, %s6, %b6 : vector<16xi8>, f32, f32
        }
        scf.yield %c4, %s4, %b4 : vector<16xi8>, f32, f32
      }
      scf.yield %c2, %s2, %b2 : vector<16xi8>, f32, f32
    }
    scf.yield %c, %sc, %b : vector<16xi8>, f32, f32
  } else {
"""

OURS_DECLS = """func.decl @fn_iq_chunk16(%is_iq2s: i1, %grid: buffer, %weight: buffer, %row_origin: offset, %block32: index, %half: index) -> (vector<16xi8>, f32, f32)

func.decl @fn_iq4xs_chunk16(%weight: buffer, %row_origin: offset, %block32: index, %half: index) -> (vector<16xi8>, f32, f32)

func.decl @fn_iq4nl_chunk16(%weight: buffer, %row_origin: offset, %block32: index, %half: index) -> (vector<16xi8>, f32, f32)

func.decl @fn_q2_0_chunk16(%weight: buffer, %row_origin: offset, %block32: index, %half: index) -> (vector<16xi8>, f32, f32)

func.decl @ggml_kquant_iq2s_grid_fill(%grid: buffer, %chunk: index)

func.decl @ggml_kquant_iq3xxs_grid_fill(%grid: buffer, %chunk: index)

"""


def once(text, old, new, what):
    if text.count(old) != 1:
        raise SystemExit(f'expert_matrix.loom: {what}: expected exactly one match, found {text.count(old)}')
    return text.replace(old, new, 1)


def edit_expert_matrix(path):
    """Edit 11: our five expert formats in the card's expert GEMM (64-row route records, the @flash_next.expert_tile
    template). A format index threads through the template; @expert_affine_coefficients branches to our chunk16
    decoders; our rows get their own byte stride; bias is off for ours (bias 0); IQ2_S's per-16 scales keep the two
    K16 WMMAs separate with a second scale in a third metadata slot; the grid formats fill a grid at template start.
    The card's own formats keep their exact code (the new branches are on compile-time constants)."""
    t = open(path).read()
    # 1. the decode function: our branch in front of the card's
    sig_old = ('func.def inline @expert_affine_coefficients(%down: i1, %q8: i1, %q5: i1, %weight: buffer, %row_origin: '
               'offset, %block32: index, %half: index) -> (vector<16xbf16>, f32, f32) {\n')
    sig_new = ('func.def inline @expert_affine_coefficients(%down: i1, %q8: i1, %q5: i1, %fn_format: index, %grid: buffer, '
               '%weight: buffer, %row_origin: offset, %block32: index, %half: index) -> (vector<16xbf16>, f32, f32) {\n')
    a = t.index(sig_old) + len(sig_old)
    b = t.index('  %wide = vector.sitofp %codes : vector<16xi8> to vector<16xf32>\n', a)
    card_body = t[a:b]
    t = t[:a] + OURS_AFFINE + ''.join('  ' + l for l in card_body.splitlines(True)) + \
        '    scf.yield %codes, %scale, %bias : vector<16xi8>, f32, f32\n  }\n' + t[b:]
    t = once(t, sig_old, sig_new, 'decode signature')
    t = once(t, 'func.call @expert_affine_coefficients(%down, %q8, %q5, %selected_weight, %weight_origin, %block, %half) : (i1, i1, i1, buffer, offset, index, index)',
             'func.call @expert_affine_coefficients(%down, %q8, %q5, %fn_format, %fn_grid, %selected_weight, %weight_origin, %block, %half) : (i1, i1, i1, index, buffer, buffer, offset, index, index)',
             'decode call')
    # 2. the template's format index (decl, def, both applies)
    t = once(t, 'template.decl @flash_next.expert_tile(%routed: i1, %down: i1, %q8: i1, %q5: i1, %capacity: index,',
             'template.decl @flash_next.expert_tile(%routed: i1, %down: i1, %q8: i1, %q5: i1, %fn_format: index, %capacity: index,', 'template decl')
    t = once(t, 'device @flash_next_expert_tiled(%routed: i1, %down: i1, %q8: i1, %q5: i1, %capacity: index,',
             'device @flash_next_expert_tiled(%routed: i1, %down: i1, %q8: i1, %q5: i1, %fn_format: index, %capacity: index,', 'template def')
    t = once(t, 'template.apply<@flash_next.expert_tile>(%routed, %down, %q8, %q5, %capacity, %rows, %columns, %wave_rows, %wave_columns, %c2, %input, %tasks, %weight, %up_weight, %output) : (i1, i1, i1, i1, ',
             'template.apply<@flash_next.expert_tile>(%routed, %down, %q8, %q5, %format, %capacity, %rows, %columns, %wave_rows, %wave_columns, %c2, %input, %tasks, %weight, %up_weight, %output) : (i1, i1, i1, i1, index, ', 'schedule apply')
    t = once(t, 'template.apply<@flash_next.expert_tile>(%false, %false, %true, %false, %capacity, %rows, %columns, %wave_rows, %wave_columns, %depth, %input, %span, %weight, %up_weight, %output) : (i1, i1, i1, i1, ',
             '%fn_card_format = index.constant 0 : index\n  template.apply<@flash_next.expert_tile>(%false, %false, %true, %false, %fn_card_format, %capacity, %rows, %columns, %wave_rows, %wave_columns, %depth, %input, %span, %weight, %up_weight, %output) : (i1, i1, i1, i1, index, ', 'shared apply')
    # 3. row stride, bias, metadata width
    stride = ''.join(f'  %fn_rb_{c} = index.constant {rb} : offset\n  %fn_is_{c} = index.cmp eq, %fn_format, %fn_code_{c} : index\n'
                     for f, (c, rb) in FN_GEMM.items())
    codes = ''.join(f'  %fn_code_{c} = index.constant {c} : index\n' for f, (c, rb) in FN_GEMM.items())
    chain = '  %fn_rs_0 = scf.select %fn_is_14, %fn_rb_14, %fn_rb_13 : offset\n' \
            '  %fn_rs_1 = scf.select %fn_is_12, %fn_rb_12, %fn_rs_0 : offset\n' \
            '  %fn_rs_2 = scf.select %fn_is_11, %fn_rb_11, %fn_rs_1 : offset\n' \
            '  %fn_rs_3 = scf.select %fn_is_10, %fn_rb_10, %fn_rs_2 : offset\n' \
            '  %fn_ten = index.constant 10 : index\n  %fn_ours_tile = index.cmp uge, %fn_format, %fn_ten : index\n'
    t = once(t, '  %row_bytes = scf.select %q8, %q8_row_bytes, %affine_row_bytes : offset\n',
             '  %card_row_bytes = scf.select %q8, %q8_row_bytes, %affine_row_bytes : offset\n' + codes + stride + chain +
             '  %row_bytes = scf.select %fn_ours_tile, %fn_rs_3, %card_row_bytes : offset\n', 'row bytes')
    t = once(t, '  %has_bias = scalar.xori %q8, %true : i1\n',
             '  %fn_no_bias = scalar.ori %q8, %fn_ours_tile : i1\n  %has_bias = scalar.xori %fn_no_bias, %true : i1\n'
             '  %fn_per16 = index.cmp eq, %fn_format, %fn_code_10 : index\n', 'bias')
    t = once(t, '  %metadata_row_bytes = index.constant 8 : offset\n', '  %metadata_row_bytes = index.constant 12 : offset\n', 'metadata width')
    t = t.replace('view<[%weight_columns]x2xf32>', 'view<[%weight_columns]x3xf32>')
    # 4. the half-1 scale of per-16 formats (packets weight_columns .. 2 weight_columns - 1 are half 1 of each column)
    t = once(t, '        %metadata_owner = index.cmp ult, %packet, %weight_columns : index\n',
             '        %metadata_owner = index.cmp ult, %packet, %weight_columns : index\n'
             '        %fn_two_columns = index.add %weight_columns, %weight_columns : index\n'
             '        %fn_in_half1 = index.cmp ult, %packet, %fn_two_columns : index\n'
             '        %fn_not_half0 = scalar.xori %metadata_owner, %true : i1\n'
             '        %fn_half1_a = scalar.andi %fn_in_half1, %fn_not_half0 : i1\n'
             '        %fn_half1_owner = scalar.andi %fn_half1_a, %fn_per16 : i1\n'
             '        scf.if %fn_half1_owner {\n'
             '          view.store %stage_scale, %metadata[%column, 2] : f32, view<[%weight_columns]x3xf32>\n'
             '        }\n', 'half-1 scale store')
    # 5. split WMMAs for per-16 formats
    t = once(t, '        %scaled = vector.fmaf %dot, %scale, %accumulator : vector<8xf32>\n',
             '        %scaled = scf.if %fn_per16 -> (vector<8xf32>) {\n'
             '          %fn_second = vector.mma %lhs_half, %rhs_half, %initial : vector<16xbf16>, vector<16xbf16>, vector<8xf32>\n'
             '          %fn_scale1_value = view.load %metadata[%metadata_column, 2] : view<[%weight_columns]x3xf32> -> f32\n'
             '          %fn_scale1 = vector.splat %fn_scale1_value : vector<8xf32>\n'
             '          %fn_first_part = vector.fmaf %half_dot, %scale, %accumulator : vector<8xf32>\n'
             '          %fn_both = vector.fmaf %fn_second, %fn_scale1, %fn_first_part : vector<8xf32>\n'
             '          scf.yield %fn_both : vector<8xf32>\n'
             '        } else {\n'
             '          %fn_chained = vector.fmaf %dot, %scale, %accumulator : vector<8xf32>\n'
             '          scf.yield %fn_chained : vector<8xf32>\n'
             '        }\n', 'per-16 WMMAs')
    # 6. the grid, filled before the work loop by every thread
    t = once(t, '  scf.for %work = [%worker to %work_count step %workers] {\n',
             '  %fn_grid_bytes = index.constant 4096 : offset\n'
             '  %fn_grid = buffer.alloca<workgroup> align(16) %fn_grid_bytes : buffer\n'
             '  %fn_wave = kernel.subgroup.id : index\n'
             '  %fn_is_iq3_grid = index.cmp eq, %fn_format, %fn_code_11 : index\n'
             '  scf.if %fn_per16 {\n    func.call @ggml_kquant_iq2s_grid_fill(%fn_grid, %fn_wave) : (buffer, index) -> ()\n  }\n'
             '  scf.if %fn_is_iq3_grid {\n    func.call @ggml_kquant_iq3xxs_grid_fill(%fn_grid, %fn_wave) : (buffer, index) -> ()\n  }\n'
             '  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n'
             '  scf.for %work = [%worker to %work_count step %workers] {\n', 'grid fill')
    # 8. the grid formats read their grid from workgroup memory inside the staging, which the depth-2 software pipeline
    #    of the block loop forbids (STRUCTURE/014: separate read-ahead load and workgroup consumer units): depth 1 for them
    t = once(t, '  template.apply<@flash_next.expert_tile>(%routed, %down, %q8, %q5, %format, %capacity, %rows, %columns, %wave_rows, %wave_columns, %c2, %input,',
             '  %fn_d10 = index.constant 10 : index\n  %fn_d11 = index.constant 11 : index\n'
             '  %fn_g10 = index.cmp eq, %format, %fn_d10 : index\n  %fn_g11 = index.cmp eq, %format, %fn_d11 : index\n'
             '  %fn_grid_format = scalar.ori %fn_g10, %fn_g11 : i1\n'
             '  %fn_depth = scf.select %fn_grid_format, %c1, %c2 : index\n'
             '  template.apply<@flash_next.expert_tile>(%routed, %down, %q8, %q5, %format, %capacity, %rows, %columns, %wave_rows, %wave_columns, %fn_depth, %input,',
             'pipeline depth')
    # 7. schedules for our codes (64-row records)
    last = t.index('// The physical launch size is independent of the selected contraction.')
    sched = ''
    for f, (c, rb) in FN_GEMM.items():
        contraction = 1 if f in ('IQ4_NL', 'Q2_0') else 0
        sched += (f'template.def<@flash_next.expert_schedule> device @fn_expert_schedule_{f.lower()}_64(%contraction: index, '
                  '%format: index, %rows: index, %input: buffer, %tasks: buffer, %weight: buffer, %up_weight: buffer, '
                  f'%output: buffer) where [eq(%contraction, {contraction}), eq(%format, {c}), eq(%rows, 64)] {{\n'
                  '  func.call @expert_matrix_schedule(%contraction, %format, %rows, %input, %tasks, %weight, %up_weight, '
                  '%output) : (index, index, index, buffer, buffer, buffer, buffer, buffer)\n  template.return\n}\n\n')
    t = t[:last] + sched + t[last:]
    first = t.index('func.decl ')
    t = t[:first] + OURS_DECLS + t[first:]
    open(path, 'w').write(t)


def edit_qsa(path):
    """The QSA projections are Q6_K in our file for the 12 main attention layers, but the same commands also run the
    MTP layer (blk.48, the predictor), whose tensors are Q8_0 in the separate MTP file. That layer keeps the card's
    own Q8 lines (engine#3482: ka3 placed the remaining fault in the MTP proposal step; read as Q6_K, the MTP layer's
    Q8_0 attn_k/v/q/output gave garbage hidden states, so the MTP router fed the card's unclamped expert kernels bad
    ids). qsa_append defines %predictor itself; qsa_queries gets the same test."""
    text = open(path).read()
    head = re.search(r'^command\.def public @flash_next_qsa_queries\([^\n]*\{\n', text, re.M)
    if not head:
        raise SystemExit('qsa_attention.loom: flash_next_qsa_queries not found')
    text = (text[:head.end()] + '  %fn_predictor_layer = index.constant 48 : index\n'
            '  %fn_predictor = index.cmp eq, %layer, %fn_predictor_layer : index\n' + text[head.end():])
    if text.count('  %predictor = index.cmp eq, %layer, %predictor_layer : index\n') != 1:
        raise SystemExit('qsa_attention.loom: qsa_append %predictor not found exactly once')
    for prefix, inputs, keep in (('key', 2560, '%predictor'), ('value', 2560, '%predictor'),
                                 ('query', 2560, '%fn_predictor'), ('output', 6144, '%fn_predictor')):
        text = q6k_site(text, prefix, inputs, keep)
    open(path, 'w').write(add_decl(text, Q6K_TEMPLATE_DECL))


def main(card, map_path, out):
    if os.path.exists(out):
        shutil.rmtree(out)
    shutil.copytree(card, out, ignore=shutil.ignore_patterns('.cache', '.git*'))
    fmap = json.load(open(map_path))
    g_groups, g_default, d_groups, d_default = edit_experts(os.path.join(out, 'program', 'dispatch', 'experts.loom'), fmap)
    ex = os.path.join(out, 'program', 'dispatch', 'experts.loom')
    shared = edit_shared(open(ex).read())   # read first: open(ex, 'w') would truncate before the read
    open(ex, 'w').write(shared)
    P = os.path.join(out, 'program')
    edit_weights_policy(os.path.join(P, 'weights.loom'))
    edit_projection(os.path.join(P, 'dispatch', 'projection.loom'))
    edit_qsa(os.path.join(P, 'qsa_attention.loom'))
    emb = os.path.join(P, 'kernel', 'embedding.loom')
    text = edit_embedding(emb)
    open(emb, 'w').write(text)
    extents = edit_vocab_extents([os.path.join(P, f) for f in ('epoch.loom', 'mtp.loom', 'head.loom', os.path.join('dispatch', 'embedding.loom'))])
    print('vocabulary extents re-sized:', extents)
    hd = os.path.join(P, 'head.loom')
    text = edit_vocabulary(hd)
    open(hd, 'w').write(text)
    edit_draft_heads(os.path.join(P, 'kernel', 'draft_vocab.loom'))
    print('libraries added:', add_our_modules(out))
    edit_files_and_lock(out)
    print('weights_bytes (ours):', edit_presets(out))
    edit_expert_matrix(os.path.join(P, 'kernel', 'expert_matrix.loom'))
    print('experts: gate/up default', g_default, {f: len(l) for f, l in g_groups}, '| down default', d_default,
          {f: len(l) for f, l in d_groups})


if __name__ == '__main__':
    main(*sys.argv[1:4])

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
"""cl-i679 (engine#679): routed gate/up rows in IQ3_XXS / IQ2_S (flashnext/experts_iq.loom, fn_iq_test_expert_gate_up)
on REAL experts of the Flash-Next UD-IQ3_XXS file, in the loom-fun card's expert launch shape, against the exact oracle:
bf16 activations x gguf-py's dequantize of the same bytes, accumulated in f64.

usage: test_iq_experts.py LOOM_RUN iq2s|iq3xxs GATE_BYTES UP_BYTES [experts] [tokens] [slots] [seed]
  GATE/UP_BYTES: the first <experts> experts of a [experts, 640, 2560] tensor, cut with dd (gguf_locate.py)."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(PKG), 'inkling2', 'tests'))
sys.path.insert(0, os.environ.get('GGUF_PY', 'gguf-py'))
from gguf import GGMLQuantizationType  # noqa: E402
from gguf.quants import dequantize  # noqa: E402
from test_mxfp8_dn import run_loom  # noqa: E402
from test_q6k_linear import bf16_round  # noqa: E402

ROOT = 'fn_iq_test_expert_gate_up'
WIDTH, ROWS = 2560, 640
FORMATS = {'iq2s': (GGMLQuantizationType.IQ2_S, 82, 1), 'iq3xxs': (GGMLQuantizationType.IQ3_XXS, 98, 0)}


def kernel_file():
    """gen/kquant_lanes.loom + experts_iq.loom as one module (the lanes replace experts_iq's declarations)."""
    lanes = open(os.path.join(PKG, 'gen', 'kquant_lanes.loom')).read()
    body = ''.join(l for l in open(os.path.join(PKG, 'experts_iq.loom')).read().splitlines(True)
                   if not l.startswith('func.decl @ggml_kquant_iq'))
    path = os.path.join(HERE, 'work', 'experts_iq_linked.loom')
    open(path, 'w').write(lanes + '\n' + body)
    return path


def main():
    loom_run, fmt, gpath, upath = sys.argv[1:5]
    experts = int(sys.argv[5]) if len(sys.argv) > 5 else 16
    tokens = int(sys.argv[6]) if len(sys.argv) > 6 else 3
    slots = int(sys.argv[7]) if len(sys.argv) > 7 else 10
    rng = np.random.default_rng(int(sys.argv[8]) if len(sys.argv) > 8 else 11)
    qtype, block_bytes, is_iq2s = FORMATS[fmt]
    row_bytes = WIDTH // 256 * block_bytes
    os.makedirs(os.path.join(HERE, 'work'), exist_ok=True)
    gate_raw, up_raw = open(gpath, 'rb').read(), open(upath, 'rb').read()
    assert len(gate_raw) == len(up_raw) == experts * ROWS * row_bytes, (len(gate_raw), experts * ROWS * row_bytes)
    wg = dequantize(np.frombuffer(gate_raw, np.uint8).reshape(experts * ROWS, row_bytes), qtype).astype(np.float64)
    wu = dequantize(np.frombuffer(up_raw, np.uint8).reshape(experts * ROWS, row_bytes), qtype).astype(np.float64)
    ids = np.stack([rng.choice(experts, slots, replace=False) for _ in range(tokens)]).astype(np.int32)
    x = (rng.standard_normal((tokens, WIDTH)) * rng.uniform(0.05, 3.0, (tokens, 1))).astype(np.float32)
    xb, xv = bf16_round(x)
    p = {}
    arrays = (('x', xb.view(np.uint8).reshape(-1)), ('ids', ids.view(np.uint8).reshape(-1)),
              ('g', np.frombuffer(gate_raw, np.uint8)), ('u', np.frombuffer(up_raw, np.uint8)),
              ('go', np.zeros(tokens * slots * ROWS * 4, np.uint8)), ('uo', np.zeros(tokens * slots * ROWS * 4, np.uint8)))
    for name, a in arrays:
        p[name] = os.path.join(HERE, 'work', f'iq_{fmt}_e{experts}_t{tokens}_{name}.npy')
        np.save(p[name], a)
    base = [loom_run, kernel_file(), '--device=amdgpu', f'--root={ROOT}',
            f'--workgroup-count={ROWS // 4},{tokens},{slots}', '--output-max-element-count=100000000']
    vals = [is_iq2s, WIDTH, ROWS, experts, slots, tokens]
    base += [f'--kernel-input-value=i32={v}' for v in vals]
    base += [f'--kernel-input-buffer=@{p[n]}' for n, _ in arrays]
    ok = True
    for which, binding, w in (('gate', 4, wg), ('up', 5, wu)):
        y = run_loom(base, binding).reshape(tokens, slots, ROWS)
        exact = np.stack([np.stack([xv[t] @ w[ids[t, s] * ROWS:(ids[t, s] + 1) * ROWS].T for s in range(slots)])
                          for t in range(tokens)])
        err = np.abs(y - exact).max() / np.abs(exact).max()
        good = err < 1e-5 and np.isfinite(y).all()
        ok &= good
        print(f'{ROOT} {fmt} {which}: experts {experts}, {tokens} tokens x {slots} slots, max|d|/max|ref| {err:.2e} -> '
              f'{"PASS" if good else "FAIL"}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()

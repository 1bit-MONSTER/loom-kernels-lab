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
"""cl-i679 (engine#679): the BUCKETED expert path (the card's kernel/expert_buckets.loom shape: route records of up to 4
routes per expert, a fixed worker set over (task, feature)) for every routed format of the Flash-Next UD-IQ3_XXS file,
on REAL experts, against gguf-py's dequantize of the same bytes x bf16 activations in f64.

usage: test_buckets.py LOOM_RUN FORMAT WEIGHT_BYTES [UP_BYTES] [seed]
  FORMAT: iq2s | iq3xxs (gate/up, fn_iq_test_bucket_gate_up; give gate and up bytes), iq4xs (gate/up rows through the
  chunk kernel; gate bytes only), iq4nl | q2_0 (down rows, fn_chunk_test_bucket with input row = route).
  Bytes: the first 16 experts of the tensor, cut with dd (gguf_locate.py)."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(PKG), 'inkling2', 'tests'))
sys.path.insert(0, os.environ.get('GGUF_PY', 'gguf-py'))
from gguf import GGMLQuantizationType as T  # noqa: E402
from gguf.quants import dequantize  # noqa: E402
from test_iq_experts import kernel_file  # noqa: E402
from test_mxfp8_dn import run_loom  # noqa: E402
from test_q6k_linear import bf16_round  # noqa: E402

EXPERTS, TOKENS, SLOTS, WORKERS = 16, 4, 10, 37
# name -> (ggml type, row bytes, width, rows, kernel, format code, gate/up?)
FORMATS = {'iq2s': (T.IQ2_S, 10 * 82, 2560, 640, 'iq', 1, True),
           'iq3xxs': (T.IQ3_XXS, 10 * 98, 2560, 640, 'iq', 0, True),
           'iq4xs': (T.IQ4_XS, 10 * 136, 2560, 640, 'chunk', 2, True),
           'iq4nl': (T.IQ4_NL, 20 * 18, 640, 2560, 'chunk', 0, False),
           'q2_0': (T.Q2_0, 10 * 18, 640, 2560, 'chunk', 1, False)}


def records(ids):
    """the card's task table: [count] then (expert, live, 4 route ids) per record, routes grouped by expert, <= 4."""
    by_expert = {}
    for route, e in enumerate(ids.reshape(-1)):
        by_expert.setdefault(int(e), []).append(route)
    recs = []
    for e in sorted(by_expert):
        r = by_expert[e]
        for i in range(0, len(r), 4):
            chunk = r[i:i + 4]
            recs.append([e, len(chunk)] + chunk + [0] * (4 - len(chunk)))
    return np.concatenate([np.array([len(recs)], np.int32), np.array(recs, np.int32).reshape(-1)]), len(recs)


def main():
    loom_run, fmt, wpath = sys.argv[1:4]
    qtype, row_bytes, width, rows, kind, code, gate_up = FORMATS[fmt]
    upath = sys.argv[4] if gate_up and kind == 'iq' else None
    rng = np.random.default_rng(int(sys.argv[5 if upath else 4]) if len(sys.argv) > (5 if upath else 4) else 17)
    raws = [open(wpath, 'rb').read()] + ([open(upath, 'rb').read()] if upath else [])
    ws = [dequantize(np.frombuffer(r, np.uint8).reshape(EXPERTS * rows, row_bytes), qtype).astype(np.float64) for r in raws]
    ids = np.stack([rng.choice(EXPERTS, SLOTS, replace=False) for _ in range(TOKENS)]).astype(np.int32)
    routes = TOKENS * SLOTS
    table, n_records = records(ids)
    # gate/up: one activation row per token, route -> token = route // SLOTS; down: one row per route (slots = 1)
    in_rows, slots_arg = (TOKENS, SLOTS) if gate_up else (routes, 1)
    x = (rng.standard_normal((in_rows, width)) * rng.uniform(0.05, 2.0, (in_rows, 1))).astype(np.float32)
    xb, xv = bf16_round(x)
    os.makedirs(os.path.join(HERE, 'work'), exist_ok=True)
    out = np.zeros(routes * rows * 4, np.uint8)
    w_arrays = [('g', np.frombuffer(raws[0], np.uint8)), ('u', np.frombuffer(raws[-1], np.uint8))]
    arrays = [('x', xb.view(np.uint8).reshape(-1)), ('tasks', table.view(np.uint8))] + w_arrays + [('go', out), ('uo', out)]
    p = {}
    for name, a in arrays:
        p[name] = os.path.join(HERE, 'work', f'bucket_{fmt}_{name}.npy')
        np.save(p[name], a)
    if kind == 'iq':
        kfile, root = kernel_file(), 'fn_iq_test_bucket_gate_up'
    else:
        kfile, root = os.path.join(PKG, 'experts_down.loom'), 'fn_chunk_test_bucket'
    args = [loom_run, kfile, '--device=amdgpu', f'--root={root}', f'--workgroup-count={WORKERS},1,1',
            '--output-max-element-count=100000000']
    args += [f'--kernel-input-value=i32={v}' for v in (code, width, rows, slots_arg, routes, n_records, WORKERS)]
    args += [f'--kernel-input-buffer=@{p[n]}' for n, _ in arrays]
    ok = True
    for which, binding, w in (('gate', 4, ws[0]), ('up', 5, ws[-1])):
        if not gate_up and which == 'up':
            continue
        y = run_loom(args, binding).reshape(routes, rows)
        exact = np.zeros((routes, rows))
        for route in range(routes):
            e = int(ids.reshape(-1)[route])
            row = route // SLOTS if gate_up else route
            exact[route] = xv[row] @ w[e * rows:(e + 1) * rows].T
        err = np.abs(y - exact).max() / np.abs(exact).max()
        good = err < 1e-5 and np.isfinite(y).all()
        ok &= good
        print(f'{root} {fmt} {which}: {n_records} records over {routes} routes, max|d|/max|ref| {err:.2e} -> '
              f'{"PASS" if good else "FAIL"}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()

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
"""engine#3482: launch the PRODUCTION expert kernels (gen/card_experts.loom, the spliced card's own signature:
epoch buffer + @flash_next.token_count + ids [tokens]x10) in the served epoch's shape, and check the values.

The box faulted at first inference with the card's shape and never with the test kernels' int32 shape. This runs the
production kernels alone (no card, no epoch), so a fault here is the kernel's and not the wiring's. Offline by default:
the epoch is the 31 MB fixed region + 112 B per capacity slot the box mapped, and gfx1151 becomes the local device target.

usage: test_launch_shape.py [--tokens N[,N...]] [--capacity N] [--slots N] [--experts N] [--limit F] [--run]
         [--loom-run CMD] [--keep] [--golden FILE]
  --run          execute; without it, write the work files and print (or save with --golden) the expected values
  --limit F      only the first F non-zero oracle values are printed (default 8)
  --golden FILE  compare against a golden written by an earlier --tokens (same seed). Same host, new epoch buffer:
                 the tokens and router ids of every shape are drawn from the same seeded stream, so two --tokens runs
                 hold identical router decisions and the per-value error is the only thing that can differ."""
import argparse
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(PKG), 'inkling2', 'tests'))
sys.path.insert(0, os.environ.get('GGUF_PY', 'gguf-py'))
from gguf import GGMLQuantizationType as T  # noqa: E402
from gguf.quants import dequantize  # noqa: E402
from test_q6k_linear import bf16_round  # noqa: E402

# the three paths that faulted on the box (engine#3482). The .w cuts hold 16 experts of the first layer's routed
# tensors: 640 rows x 2560 wide for gate/up, 2560 rows x 640 wide for down, at the file's own quant type
KERNELS = {
    'expert_gate_up_iq3xxs': dict(path='gate_up', qtype=T.IQ3_XXS, block=98, width=2560, rows=640, cuts=2),
    'expert_down_iq4nl': dict(path='down', qtype=T.IQ4_NL, block=18, width=640, rows=2560, cuts=1),
    'expert_gate_up_iq4xs': dict(path='gate_up', qtype=T.IQ4_XS, block=136, width=2560, rows=640, cuts=2),
}
# A row is width//32 blocks: test_buckets.py cuts 10*98 = 980 bytes for a 2560 gate/up row and 20*18 = 360 for a 640
# down row, and gguf-py's dequantize reads the first 256 values of a row as 2 x 128 groups, the rest as one group per
# 128 (measured: r0[256:] == concat of blocks 1..9, so the second half of a 256-wide group stays a separate block).
GROUPS_PER_128 = 4


BPV = {T.IQ3_XXS: 256, T.IQ4_XS: 256, T.IQ2_S: 256, T.IQ4_NL: 32, T.Q2_0: 32}  # values per block, llama.cpp


def row_bytes_for(width, qtype, block):
    # 256-value blocks: 980 B (IQ3_XXS) or 1360 B (IQ4_XS) per 2560 gate/up row; 32-value: 360 B (IQ4_NL) per 640 row
    return width // BPV[qtype] * block


FIXED_REGION = 31 * 1024 * 1024  # the epoch's fixed region, from the faulting addresses (28-29.5 MB in)
SLOT_BYTES = 112
BUSY_MARKERS = ('box-hold: gpu busy', '.lock: Permission denied', '.who: Permission denied')  # another holder's lock


def kernel_file():
    """gen/card_experts.loom + the proven per-format bodies it declares (gen/kquant_lanes.loom, experts_iq.loom,
    experts_down.loom). The test kernels in those files stay in: only the exported @root is launched."""
    parts = ['gen/kquant_lanes.loom', 'experts_iq.loom', 'experts_down.loom', 'gen/card_experts.loom']
    path = os.path.join(HERE, 'work', 'card_experts_linked.loom')
    open(path, 'w').write('\n'.join(open(os.path.join(PKG, p)).read() for p in parts))
    return path


def epoch_bytes(capacity, device):
    """The epoch buffer: the box's 31 MB fixed region + 112 B per slot, token_count as a u32. Built without device
    access: an ordinary page-aligned buffer that loom-run copies to --device=amdgpu; a fault inside the kernel then
    lands on our own mapping, which is the case to explain."""
    return np.zeros(FIXED_REGION + SLOT_BYTES * capacity, np.uint8)


def oracle(name, spec, experts, tokens, slots, ids, x, raws):
    """The exact answer: bf16 activations x gguf-py's dequantize of the same bytes, in f64. raws = the cut for each
    weight binding (2 for gate/up)."""
    if spec['path'] == 'down':
        # the down kernel reads its own activation: row `t` of its input, (2560 values), as @fn_chunk_partial walks it
        w = _weights(raws[0], spec, experts)
        flat = x.reshape(tokens, slots * 2560)[:, :spec['width']]
        out = np.empty((tokens, slots, spec['rows']), np.float64)
        for t in range(tokens):
            for s in range(slots):
                row = ids[t, s] * spec['rows']
                out[t, s] = flat[t] @ w[row:row + spec['rows']].T
        return out
    gate, up = (_weights(raw, spec, experts) for raw in raws[:2])
    return np.array([[expert_swiglu(x[t, 0] @ gate[ids[t, s] * spec['rows']:(ids[t, s] + 1) * spec['rows']].T,
                                   x[t, 0] @ up[ids[t, s] * spec['rows']:(ids[t, s] + 1) * spec['rows']].T)
                      for s in range(slots)] for t in range(tokens)])


def expert_swiglu(gate, up):
    """@expert_swiglu: bf16(silu(gate) * up)."""
    return (gate / (1.0 + np.exp(-gate)) * up)


def _weights(raw, spec, experts):
    """The cut as (experts*rows, width) f64, dequantized one row per call.
    gguf-py emits one value per array element times the block's value count, so a row-sized call's output size does
    not reveal the row width; llama.cpp's blocking does (256-value blocks for IQ3_XXS/IQ4_XS/IQ2_S, 32 for
    IQ4_NL/Q2_0), and a row is width/BPV blocks. Verified block by block against gguf-py fed one block at a time."""
    rb = row_bytes_for(spec['width'], spec['qtype'], spec['block'])
    b = np.frombuffer(raw, np.uint8)[:experts * spec['rows'] * rb].reshape(experts * spec['rows'], rb)
    w = np.stack([dequantize(row.copy(), spec['qtype'])[:spec['width']] for row in b])
    return w.astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokens', default='1')
    ap.add_argument('--capacity', type=int, default=0)
    ap.add_argument('--slots', type=int, default=10)
    ap.add_argument('--experts', type=int, default=2)
    ap.add_argument('--kernels', default=','.join(KERNELS))
    ap.add_argument('--limit', type=int, default=8)
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--loom-run', default='loom-run')
    ap.add_argument('--small-epoch', action='store_true',
                    help='token_count at offset 0, no 31 MB region: separates the epoch buffer from the kernel')
    ap.add_argument('--epoch', default='', help='a real epoch file (the box makes one per capacity); default: ours')
    ap.add_argument('--keep', action='store_true', help='target the card ABI (gfx11-generic) instead of rewriting it')
    ap.add_argument('--box', action='store_true', help='target gfx1151 and --loom-run ../tools/loom-run-box')
    ap.add_argument('--golden', default='', help='offline: write the oracle here; --run: compare the kernel to it')
    ap.add_argument('--warmup', type=int, default=1, help='--run: identical launches before the graded one')
    ap.add_argument('--busy-exit', type=int, default=None,
                    help='exit with this status (e.g. 75) when box-hold refuses the GPU, instead of counting it as a failure')
    ap.add_argument('--weights', default='', help='«kernel>=<w0.w>[,<w1.w>]» per --kernels entry, in weight order')
    a = ap.parse_args()
    if a.box and a.loom_run == 'loom-run':
        a.loom_run = os.path.join(os.path.dirname(PKG), 'tools', 'loom-run-box')
    shapes = [int(v) for v in a.tokens.split(',')]
    retry = a.busy_exit or 0
    work = os.path.join(HERE, 'work')
    os.makedirs(work, exist_ok=True)
    cuts = [c for c in a.weights.split(';') if c]
    wfiles = {k: [f for f in v.split(',') if f] for k, v in (c.split('=', 1) for c in cuts)}
    kfile = kernel_file()
    device = 'gfx11-generic' if a.keep else ('gfx1151' if a.box else 'gfx1201')
    if not a.keep:
        # gen/kquant_lanes.loom pins amdgpu.target<gfx11-generic>; a gfx12 device refuses it (TARGET/052) and the
        # box's gfx1151 needs the local target as the other tests use
        text = open(kfile).read().replace('amdgpu.target<gfx11-generic>', f'amdgpu.target<{device}>')
        kfile = os.path.join(work, f'card_experts_{device}.loom')
        open(kfile, 'w').write(text)
    # one seeded stream for every shape, so a longer run is a prefix of the tokens this one sees
    rng = np.random.default_rng(3482)
    ids = np.stack([rng.choice(a.experts, a.slots * max(shapes), replace=True) for _ in range(max(shapes))]).astype(np.int32)
    x = (rng.standard_normal((max(shapes), a.slots, 2560)) * rng.uniform(0.05, 3.0, (max(shapes), a.slots, 1))
         ).astype(np.float32)
    xb, _ = bf16_round(x.reshape(-1, 2560))
    xb = xb.reshape(max(shapes), a.slots, 2560)
    goldens = {}
    if a.golden and a.run:
        for name in a.kernels.split(','):
            for tokens in shapes:
                gpath = f'{a.golden}.{name}.{tokens}.npy'
                if not os.path.exists(gpath):
                    print(f'  no golden at {gpath}: run offline with --golden {a.golden} first')
                    return 2
                goldens[name, tokens] = np.load(gpath)
    ok = True
    for name in a.kernels.split(','):
        spec = KERNELS[name]
        raws = [open(f, 'rb').read() for f in wfiles.get(name, [])] if name in wfiles else []
        path = os.path.join(work, f'ls_{name}.w')
        if not raws and not os.path.exists(path):
            print(f'  no weight cut at {path}: cut the first {a.experts} experts with gguf_locate.py + dd first')
            return 2
        raw_bytes = row_bytes_for(spec['width'], spec['qtype'], spec['block']) * spec["rows"] * a.experts
        need = raw_bytes * spec['cuts']
        if name != 'expert_gate_up_iq3xxs':
            pass
        if len(raws) < spec['cuts']:
            # no per-binding cuts given: reuse one cut for every binding (same shape, still exercises the wiring)
            raw = open(path, 'rb').read()
            if len(raw) < raw_bytes:
                print(f'  weight cut of {len(raw)} bytes, need {need} for {a.experts} experts')
                return 2
            raws = raws or [raw]
        raws = [raw[:raw_bytes] for raw in raws]
        raws = (raws * spec['cuts'])[:spec['cuts']]  # one cut per binding; --weights gives the real gate and up
        for tokens in shapes:
            capacity = a.capacity or tokens
            if a.small_epoch:
                # isolate the harness's own new input: token_count at the very start, no 31 MB fixed region
                epoch = np.zeros(SLOT_BYTES * capacity, np.uint8)
                np.frombuffer(epoch, np.uint32, 1, SLOT_BYTES * (capacity - 1))[:] = tokens
            elif a.epoch:
                epoch = np.fromfile(a.epoch, np.uint8)
            else:
                epoch = epoch_bytes(capacity, 'amdgpu')
            at = 0 if a.small_epoch else FIXED_REGION + SLOT_BYTES * (capacity - 1)
            if epoch.size < at + 4:
                print(f'  epoch {a.epoch}: {epoch.size} bytes, need {at + 4}')
                return 2
            np.frombuffer(epoch, np.uint32, 1, at)[:] = tokens
            tok = ids[:tokens]
            ref = oracle(name, spec, a.experts, tokens, a.slots, tok, xb[:tokens], raws)
            tag = f'{name} tokens={tokens} capacity={capacity} slots={a.slots} experts={a.experts}'
            if not a.run:
                if a.golden:
                    gpath = f'{a.golden}.{name}.{tokens}.npy'
                    np.save(gpath, ref)
                    print(f'{tag}: oracle saved to {gpath}')
                flat = ref.reshape(-1)
                shown = [(i, float(v)) for i, v in enumerate(flat) if v != 0.0][:a.limit]
                print(f'{tag}: first {len(shown)} non-zero oracle values ' +
                      ' '.join(f'{i}:{v:.9g}' for i, v in shown))
                continue
            files = {}
            arrays = [('epoch', epoch), ('x', xb[:tokens].view(np.uint8).reshape(-1)),
                      ('ids', tok.view(np.uint8).reshape(-1))]
            arrays += [(f'w{i}', np.frombuffer(raw, np.uint8)) for i, raw in enumerate(raws)]
            arrays.append(('out', np.zeros(tokens * a.slots * spec['rows'] * 2, np.uint8)))
            for key, arr in arrays:
                files[key] = os.path.join(work, f'ls_{name}_{tokens}_{key}.npy')
                np.save(files[key], arr)
            args = [a.loom_run, kfile, '--device=amdgpu', f'--root={name}',
                    f'--workgroup-count={160 if spec["path"] == "gate_up" else 640},{tokens},{a.slots}',
                    '--output-max-element-count=32000000', '--kernel-input-value=i1=1']
            buffers = ['epoch', 'x', 'ids'] + [f'w{i}' for i in range(spec['cuts'])] + ['out']
            args += [f'--kernel-input-buffer=@{files[k]}' for k in buffers]
            warm = [subprocess.run(args, capture_output=True, text=True, timeout=900)
                    for _ in range(a.warmup)]  # same rows, same buffers: a fault on a repeat is a bug too
            if any(w in x.stderr for x in warm for w in BUSY_MARKERS):
                raise SystemExit(retry)
            bad = [x for x in warm if x.returncode != 0]
            if bad:
                print(f'{tag}: warmup loom-run rc={bad[0].returncode}\n{bad[0].stdout[-1500:]}\n{bad[0].stderr[-1500:]}')
                ok = False
                continue
            r = subprocess.run(args, capture_output=True, text=True, timeout=900)
            if any(w in r.stderr for w in BUSY_MARKERS):
                # the lock is held by another agent's run (or root re-created it unreadable): not a kernel result
                raise SystemExit(retry)
            if r.returncode != 0:
                print(f'{tag}: loom-run rc={r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}')
                if r.returncode < 0 or not (r.stdout + r.stderr).strip():
                    print('  (killed by a signal, or silent death: most likely the GPU died with the dispatch)')
                    print('  dmesg tail:', subprocess.run(['dmesg', '-T'], capture_output=True, text=True
                                                          ).stdout.splitlines()[-6:])
                ok = False
                continue
            import re
            blocks = re.split(r'binding\[(\d+)\]: hal.buffer_view\n', r.stdout)
            got = {int(blocks[i]): blocks[i + 1] for i in range(1, len(blocks), 2)}
            vals = got[len(buffers) - 1].strip().split('\n')[0].split('=', 1)[1].split()
            if '...' in vals:
                print(f'{tag}: loom-run truncated the output')
                ok = False
                continue
            y = np.array([int(v) for v in vals], np.uint8).view(np.float32).astype(np.float64)
            y = y.reshape(tokens, a.slots, spec['rows'])
            if (name, tokens) in goldens:
                g = goldens[name, tokens].reshape(-1)
                if g.size != y.size:
                    print(f'{tag}: golden holds {g.size} values, this run {y.size}')
                    ok = False
                    continue
                err = float(np.max(np.abs(y.reshape(-1) - g) / np.maximum(np.abs(g), 1e-30)))
                good = err <= 1.5e-2 and np.isfinite(y).all()  # bf16 output: one ulp is ~7.8e-3
                print(f'{tag}: vs golden max rel {err:.2e} -> {"PASS" if good else "FAIL"}')
                ok &= good
                continue
            err = float(np.max(np.abs(y - ref)) / np.max(np.abs(ref)))
            good = err < 1e-5 and np.isfinite(y).all()
            print(f'{tag}: max|d|/max|ref| {err:.2e} -> {"PASS" if good else "FAIL"}')
            ok &= good
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())

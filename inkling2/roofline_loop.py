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
"""cl-nvfp4 (loom-optimize-all, 28 Nov): Inkling-2-Mini decode bytes/token WITH the inkling2 loop, from the GGUF.
loom-roofline's roofline.py has no inkling2 node: it reads every layer once (2.315 GB/token -> 98.5 tok/s), but a token
runs the core layers num_loops times (block passes = outer layers + num_loops x core layers). This counts per-layer
bytes (routed experts scaled by expert_used_count / expert_count; the head read in full; the embedding 1 row ~ 0) and
adds (num_loops - 1) extra passes over the core layers. Optional --mxfp8-l20-23: the native card reads layers 20-23's
routed experts as published MXFP8 (8.25 bits/value) instead of the GGUF's Q8_0 (8.5).
usage: roofline_loop.py <gguf> <gguf-py dir> [--core 6-17] [--loops 3] [--bw 228] [--mxfp8-l20-23]"""
import collections, re, sys

gg, gpy = sys.argv[1], sys.argv[2]
args = sys.argv[3:]
def opt(name, default):
    return args[args.index(name) + 1] if name in args else default
c0, c1 = (int(x) for x in opt("--core", "6-17").split("-"))
LOOPS, BW, MX = int(opt("--loops", "3")), float(opt("--bw", "228")), "--mxfp8-l20-23" in args
sys.path.insert(0, gpy)
import gguf  # noqa: E402

r = gguf.GGUFReader(gg)
def field(name):
    f = r.fields.get(name)
    if f is None or not f.data: return None
    v = f.parts[f.data[0]]
    if f.types and f.types[0] == gguf.GGUFValueType.STRING: return bytes(v).decode(errors="replace")
    return v.tolist()[0]
arch = field("general.architecture")
E, K = field(f"{arch}.expert_count"), field(f"{arch}.expert_used_count")
print(f"arch {arch}  experts {E} used {K}  loops {LOOPS} over core layers {c0}-{c1}")
per = collections.defaultdict(float); kind = collections.defaultdict(float); head = 0.0
for t in r.tensors:
    b = float(t.n_bytes); m = re.match(r"blk\.(\d+)\.(.+)", t.name)
    if not m:
        if t.name.startswith("output.") and "norm" not in t.name: head += b
        continue
    L, n = int(m.group(1)), m.group(2)
    if "_exps" in n:
        b *= K / E
        if MX and 20 <= L <= 23 and t.tensor_type.name == "Q8_0": b *= 8.25 / 8.5
        k = "experts"
    elif "shexp" in n: k = "shared"
    elif n.startswith(("attn", "ssm", "time_mix")): k = "attn"
    else: k = "other"
    per[L] += b; kind[k] += b
core = sum(per[L] for L in per if c0 <= L <= c1)
one = sum(per.values()) + head
tot = one + (LOOPS - 1) * core
print("per-pass layer bytes by kind (GB):", {k: round(v / 1e9, 3) for k, v in kind.items()}, f" head {head / 1e9:.3f}")
print(f"one pass {one / 1e9:.3f} GB; core layers {c0}-{c1}: {core / 1e9:.3f} GB/pass; + {LOOPS - 1} extra core passes = "
      f"{tot / 1e9:.3f} GB/token")
print(f"undrafted decode ceiling @ {BW:g} GB/s: {BW / (tot / 1e9):.1f} tok/s  (roofline.py's no-loop figure: "
      f"{BW / (one / 1e9):.1f})")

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
"""cl-nvfp4 native-format program, M0: run ONE Loom kernel on the GPU with numpy inputs and read its outputs back
(loom-run), then score it against a native/ref.py oracle. Every native kernel test goes through this, on the dev host
(gfx1201, local) or on the box (gfx1151: run the same command inside a box-hold ticket).
  run_kernel(loom_run, kfile, root, workgroups, scalars, buffers, outputs) -> {binding: np.ndarray}
    scalars: [("i32", 1152), ...] in launch order (index args are i32 on loom-run's ABI)
    buffers: [np.ndarray, ...] in launch order (any dtype; passed as raw bytes)
    outputs: {binding index: np dtype}
  score(got, want) -> max|d| / max|want|"""
import os, re, subprocess, tempfile
import numpy as np


def run_kernel(loom_run, kfile, root, workgroups, scalars, buffers, outputs, timeout=900, extra=()):
    with tempfile.TemporaryDirectory(prefix="native-") as td:
        paths = []
        for i, b in enumerate(buffers):
            p = os.path.join(td, f"b{i}.npy"); np.save(p, np.ascontiguousarray(b).view(np.uint8).reshape(-1)); paths.append(p)
        args = [loom_run, kfile, "--device=amdgpu", f"--root={root}",
                f"--workgroup-count={','.join(str(w) for w in workgroups)}", "--output-max-element-count=1000000000"]
        args += [f"--kernel-input-value={t}={v}" for t, v in scalars]
        args += [f"--kernel-input-buffer=@{p}" for p in paths] + list(extra)
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"loom-run rc={r.returncode}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    blocks = re.split(r"binding\[(\d+)\]: hal.buffer_view\n", r.stdout)
    got = {int(blocks[i]): blocks[i + 1] for i in range(1, len(blocks), 2)}
    out = {}
    for idx, dt in outputs.items():
        vals = got[idx].strip().split("\n")[0].split("=", 1)[1].split()
        if "..." in vals:
            raise RuntimeError(f"loom-run truncated binding {idx}")
        out[idx] = np.array([int(v) for v in vals], np.uint8).view(dt)
    return out


def score(got, want):
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    return float(np.abs(got - want).max() / max(np.abs(want).max(), 1e-300))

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
# Copyright 2026 1bit-MONSTER. Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file
# except in compliance with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""cl-loomfun LB27: per GGUF (sparse copies OK), its tensor types: {type: count} and the bytes per type. usage: types.py DIR OUT.json"""
import glob, json, os, sys
from collections import Counter
import gguf
out = {}
for p in sorted(glob.glob(os.path.join(sys.argv[1], "*.gguf"))):
    r = gguf.GGUFReader(p)
    c, b = Counter(), Counter()
    for t in r.tensors:
        n = t.tensor_type.name; c[n] += 1; b[n] += int(t.n_bytes)
    out[os.path.basename(p)] = {"count": dict(c), "bytes": dict(b)}
    print(os.path.basename(p), " ".join(f"{k}:{v}" for k, v in sorted(c.items())))
json.dump(out, open(sys.argv[2], "w"), indent=1)

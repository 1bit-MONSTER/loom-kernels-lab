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
"""cl-loomfun LB27: sha256 over a GGUF's tokenizer arrays (tokenizer.ggml.tokens + merges + token_type) - two files with the
same hash share a tokenizer.json. usage: vocab_hash.py GGUF (sparse copy OK)"""
import hashlib, sys
import gguf
r = gguf.GGUFReader(sys.argv[1]); h = hashlib.sha256()
for k in ("tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type"):
    f = r.fields.get(k)
    h.update(k.encode())
    if f is None: h.update(b"<none>"); continue
    for i in f.data: h.update(bytes(f.parts[i]))
print(h.hexdigest())

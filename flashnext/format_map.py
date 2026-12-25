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
# format_map.py <split.gguf> [split.gguf ...] > format_map.json
#
# The per-layer tensor formats of a (split) GGUF, from the headers only (a 16 MB head of each split is enough): the
# input of the Flash-Next splice, which replaces the card's hard-coded layer -> format tests (dispatch/experts.loom)
# with the file's own. Output: {"layers": {"<n>": {"<role>": "<TYPE>", ...}}, "globals": {"<name>": "<TYPE>"},
# "census": {"<role> <TYPE>": count}}.
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_locate  # noqa: E402


def tensors(path):
    """(name, type) for every tensor in one split's header."""
    out = []

    def capture(*args):
        out.append(args)
    import builtins
    real = builtins.print
    builtins.print = lambda *a, **k: capture(*a)
    try:
        gguf_locate.main(path, set())
    finally:
        builtins.print = real
    return [(a[0], a[1]) for a in out]


def main(paths):
    layers = collections.defaultdict(dict)
    globals_ = {}
    census = collections.Counter()
    for path in paths:
        for name, ty in tensors(path):
            parts = name.split('.')
            if parts[0] == 'blk':
                role = '.'.join(parts[2:-1]) if parts[-1] == 'weight' else '.'.join(parts[2:])
                layers[int(parts[1])][role] = ty
                census[f'{role} {ty}'] += 1
            else:
                globals_[name] = ty
    json.dump({'layers': {str(k): layers[k] for k in sorted(layers)}, 'globals': dict(sorted(globals_.items())),
               'census': dict(sorted(census.items()))}, sys.stdout, indent=1)
    sys.stdout.write('\n')


if __name__ == '__main__':
    main(sys.argv[1:])

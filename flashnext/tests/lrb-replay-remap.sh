#!/usr/bin/env bash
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
# cl-i679: replay a run recorded by inkling2/tests/loom-run-batch.sh from another checkout path. The record key is
# the sha256 of the argument list, which includes absolute paths; LRB_FROM/LRB_TO map this checkout's prefix back
# to the one that recorded it. LRB_MODE=replay semantics are unchanged (print stdout, exit with the recorded rc).
set -euo pipefail
args=(); for a in "$@"; do args+=("${a//${LRB_TO:?}/${LRB_FROM:?}}"); done
key=$(printf '%s\n' "${args[@]}" | sha256sum | cut -c1-16); d=$LRB_DIR/$key
[ -f "$d/stdout" ] || { echo "no recorded run for $key" >&2; exit 4; }
cat "$d/stdout"; cat "$d/stderr" >&2 || true; exit "$(cat "$d/rc")"

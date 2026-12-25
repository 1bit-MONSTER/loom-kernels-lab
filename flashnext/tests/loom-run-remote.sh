#!/bin/bash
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
# Run a loom-run invocation on "$BOX_HOST": copy the module and every --kernel-input-buffer file, execute there.
set -u
RD=/tmp/lrb-remote-$RANDOM; mkdir -p /tmp/lrb-local
HOST="$BOX_HOST"
ssh -o ConnectTimeout=8 $HOST "mkdir -p $RD" || exit 70
args=(); tty=0
for a in "$@"; do
  case "$a" in
    --kernel-input-buffer=@*)
      f=${a#--kernel-input-buffer=@}
      b=$(basename "$f")
      scp -q "$f" "$HOST:$RD/$b" || exit 71
      args+=("--kernel-input-buffer=@$RD/$b")
      ;;
    -*)
      args+=("$a")
      ;;
    *)
      if [ -f "$a" ]; then b=$(basename "$a"); scp -q "$a" "$HOST:$RD/$b" || exit 72; args+=("$RD/$b"); else args+=("$a"); fi
      ;;
  esac
done
q=$(printf '%q ' "${args[@]}")
ssh -o ConnectTimeout=8 $HOST "${WORK_DIR:-work}/cl-i679/hrxloom030/scripts/loom-run $q; rc=\$?; rm -rf $RD; exit \$rc"

#!/bin/sh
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
# cl-nvfp4 M4(b) Qwen3.8 splice suite on gfx1151 (one box-hold gpu ticket, RAM < 2 GiB): rdna3 + plain twins vs the oracle.
export PYTHONPATH=${WORK_DIR:-work}/cl-nvfp4/pylib IREE_HAL_AMDGPU_LIBHSA_PATH=/opt/rocm-therock/lib/libhsa-runtime64.so.1
ulimit -l unlimited
B=${WORK_DIR:-work}/cl-nvfp4/hrxloom030/hrx_loom-0.3.0.data/scripts; T=${WORK_DIR:-work}/cl-nvfp4/native-test; Q=$T/q38-quark-llm.loom
cd $T/qwen38
python3 tests/test_values_twin.py $B/loom-run $Q 2>&1 | tail -3
python3 tests/test_icodes_twin.py $B/loom-run $Q 2>&1 | tail -4
python3 tests/test_gemm_twin.py $B/loom-run $Q store store_m128 2>&1 | tail -3
python3 tests/test_swiglu_twin.py $B/loom-run $Q swiglu swiglu_m128 2>&1 | tail -4
echo "== box_q38 done $(date -u +%H:%MZ)"

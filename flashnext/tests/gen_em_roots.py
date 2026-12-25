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
# gen_em_roots.py OUT.loom: test roots that apply @flash_next.expert_schedule with CONSTANT (contraction, format, rows),
# so the spliced expert GEMM compiles per format without a command context (a standalone @expert_matrix compile cannot
# select its schedule: LOWERING/045, on the stock card too). Link with the card s vision-source libraries + --root=@fn_em_*.
import sys
cases = [('card_q4k_gate', 0, 2), ('iq2s_gate', 0, 10), ('iq3xxs_gate', 0, 11), ('iq4xs_gate', 0, 12), ('iq4nl_down', 1, 13), ('q2_0_down', 1, 14)]
out = ['config.decl @flash_next.token_count : %value: index where [range(%value, 1, 32768)]',
       'amdgpu.target<gfx11-generic> @fn_em_test_wave32 {subgroup_size = 32}',
       'template.decl @flash_next.expert_schedule(%contraction: index, %format: index, %rows: index, %input: buffer, %tasks: buffer, %weight: buffer, %up_weight: buffer, %output: buffer)']
for name, contraction, fmt in cases:
    out.append(f'''kernel.def target(@fn_em_test_wave32) export("fn_em_{name}") @fn_em_{name}() {{
  %workers = index.constant 1280 : index
  %threads = index.constant 256 : index
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%workers, %c1, %c1) workgroup_size(%threads, %c1, %c1) : index
}} launch(%input: buffer, %tasks: buffer, %weight: buffer, %up_weight: buffer, %output: buffer) {{
  %contraction = index.constant {contraction} : index
  %format = index.constant {fmt} : index
  %rows = index.constant 64 : index
  template.apply<@flash_next.expert_schedule>(%contraction, %format, %rows, %input, %tasks, %weight, %up_weight, %output) : (index, index, index, buffer, buffer, buffer, buffer, buffer)
  kernel.return
}}''')
open(sys.argv[1], 'w').write('\n\n'.join(out) + '\n')

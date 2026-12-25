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
# reads the HF token from stdin (never a command line or a file) and starts qa-gated.sh in the background with it in the env
read -r HF_TOKEN; export HF_TOKEN; cd ${WORK_DIR:-work}/cl-i679/qa || exit 1
CONV=${WORK_DIR:-work}/cl-i679/qa/conv setsid nohup bash qa-gated.sh > qa-gated.out 2>&1 < /dev/null &
echo started $!

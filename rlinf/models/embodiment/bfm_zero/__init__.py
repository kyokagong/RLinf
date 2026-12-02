# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Native RLinf implementation of BFM-Zero (FB-CPR-Aux) policy and buffers."""

from .bfm_zero_policy import BFMZeroPolicy, get_model
from .buffers import (
    BFMReplayBuffer,
    BFMReplayBuffer2D,
    ExpertTrajectoryBuffer,
    ZBuffer,
)
from .ipc import (
    FlatDictBuffer,
    FlatTensorPacker,
    act_packet_schema,
    eval_obs_packet_schema,
    obs_packet_schema,
    sync_param_names,
    transition_packet_schema,
    use_direct_weight_sync,
)

__all__ = [
    "BFMReplayBuffer",
    "BFMReplayBuffer2D",
    "BFMZeroPolicy",
    "ExpertTrajectoryBuffer",
    "FlatDictBuffer",
    "FlatTensorPacker",
    "ZBuffer",
    "act_packet_schema",
    "eval_obs_packet_schema",
    "get_model",
    "obs_packet_schema",
    "sync_param_names",
    "transition_packet_schema",
    "use_direct_weight_sync",
]

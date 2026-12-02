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

"""Standalone MJLab humanoid simulation backend for RLinf."""

from .mjlab_bfm_env import MJLabQ1BFMEnv
from .reset_sampler import (
    BaseResetSampler,
    CategoryWeightedResetSampler,
    ReturnPrioritizedResetSampler,
    UniformResetSampler,
    build_reset_sampler,
)

REGISTER_MJLAB_ENVS = {
    "Q1-BFMZero-v1": MJLabQ1BFMEnv,
}

__all__ = [
    "BaseResetSampler",
    "CategoryWeightedResetSampler",
    "MJLabQ1BFMEnv",
    "REGISTER_MJLAB_ENVS",
    "ReturnPrioritizedResetSampler",
    "UniformResetSampler",
    "build_reset_sampler",
]

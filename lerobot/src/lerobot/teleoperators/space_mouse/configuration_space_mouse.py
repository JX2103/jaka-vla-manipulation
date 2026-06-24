#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

from dataclasses import dataclass

from ..config import TeleoperatorConfig

@dataclass
class SpaceMouseAxisScale:
    x: float = 1.0
    y: float = 1.0
    z: float = 1.0
    rollx: float = 1.0
    rolly: float = 1.0
    rollz: float = 1.0

@TeleoperatorConfig.register_subclass("space_mouse")
@dataclass
class SpaceMouseTeleopConfig(TeleoperatorConfig):
    # TODO(Steven): Consider setting in here the keys that we want to capture/listen
    use_gripper: bool = True
    lock_rotation: bool = False
    deadzone: float = 0.03
    scale_x: float = 2.0
    scale_y: float = 2.0
    scale_z: float = 2.0
    scale_roll: float = 0.004
    scale_pitch: float = 0.004
    scale_yaw: float = -0.015

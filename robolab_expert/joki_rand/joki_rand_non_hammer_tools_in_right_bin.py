# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import isaaclab.envs.mdp as mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from robolab.core.scenes.utils import import_scene
from robolab.core.task.conditionals import object_in_container, pick_and_place
from robolab.core.task.task import Task


# ---- added by robolab_expert/gen_rand_tasks.py: random start poses for expert data
from isaaclab.managers import EventTermCfg as _JokiEventTerm  # noqa: E402
from isaaclab.utils import configclass as _joki_configclass  # noqa: E402
from robolab.core.events.reset_pose import reset_pose_uniform as _joki_reset_pose_uniform  # noqa: E402


@_joki_configclass
class JokiRandEvents:
    randomize_init_pose = _JokiEventTerm(
        func=_joki_reset_pose_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (0.0, 0.0), "yaw": (-0.4, 0.4)},
            "velocity_range": {},
            "asset_cfg": ['left_bin', 'right_bin', 'red_hammer', 'husky_hammer', 'cordless_drill', 'spring_clamp'],
            "reset_to_default_otherwise": True,
            "use_collision_check": True,
        },
    )


@configclass
class NonHammerToolsInRightBinTerminations:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(func=object_in_container, params={"object": ["cordless_drill", "spring_clamp"], "container": "right_bin", "logical": "all", "require_gripper_detached": True})

@dataclass
class NonHammerToolsInRightBinTaskJokiRand(Task):
    contact_object_list = ["left_bin", "right_bin", "red_hammer", "husky_hammer", "cordless_drill", "spring_clamp", "table"]
    scene = import_scene("tools_container.usda", contact_object_list)
    terminations = NonHammerToolsInRightBinTerminations
    events = JokiRandEvents
    instruction = {
        "default": "Put the non-hammer tools in the right bin",
        "vague": "Sort non-hammer tools to the right",
        "specific": "Pick up the cordless drill and the spring clamp and place both in the bin on the right side, leaving the hammers untouched",
    }
    episode_length_s: int = 180
    attributes = ['semantics', 'spatial', 'sorting']
    subtasks = [
        pick_and_place(
            object=["cordless_drill", "spring_clamp"],
            container="right_bin",
            logical="all",
            score=1.0
        )
    ]

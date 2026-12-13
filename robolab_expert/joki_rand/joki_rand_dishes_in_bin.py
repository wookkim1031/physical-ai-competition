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
            "asset_cfg": ['mug', 'mug_01', 'bowl', 'grey_bin', 'banana_near', 'banana_far', 'rubiks_cube_top', 'rubiks_cube_middle', 'rubiks_cube_bottom', 'ketchup_bottle'],
            "reset_to_default_otherwise": True,
            "use_collision_check": True,
        },
    )


@configclass
class DishesInBinTerminations:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(func=object_in_container, params={"object": ["mug", "mug_01", "bowl"], "container": "grey_bin", "logical": "all", "require_gripper_detached": True})

@dataclass
class DishesInBinTaskJokiRand(Task):
    contact_object_list = ["mug", "mug_01", "bowl", "grey_bin", "table", "banana_near", "banana_far", "rubiks_cube_top", "rubiks_cube_middle", "rubiks_cube_bottom", "ketchup_bottle"]
    scene = import_scene("mugs2_bananas2_ketchup_rubiks3_bin.usda", contact_object_list)
    terminations = DishesInBinTerminations
    events = JokiRandEvents
    instruction = {
        "default": "Put the dishware in the grey bin",
        "vague": "Put away dishes",
        "specific": "Pick up the two mugs and a bowl from the table and place them into the grey bin",
    }
    episode_length_s: int = 180
    attributes = ['vague', 'semantics']
    subtasks = [
        pick_and_place(
            object=["mug", "mug_01", "bowl"],
            container="grey_bin",
            logical="all",
            score=1.0
        )
    ]

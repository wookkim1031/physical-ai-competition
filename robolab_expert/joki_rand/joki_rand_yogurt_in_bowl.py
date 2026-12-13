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
            "asset_cfg": ['bowl', 'banana', 'bagel_07', 'coffee_can', 'banana_01', 'yogurt_cup', 'coffee_pot', 'ceramic_mug', 'pitcher', 'fork_big', 'spoon_big', 'apple_01', 'orange2', 'milk_carton', 'orange_juice_carton', 'bagel_01', 'bagel_02', 'plate_small', 'plate_large'],
            "reset_to_default_otherwise": True,
            "use_collision_check": True,
        },
    )


@configclass
class Terminations:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(
        func=object_in_container,
        params={
            "object": "yogurt_cup",
            "container": "bowl",
            "require_gripper_detached": True
        },
    )


@dataclass
class YogurtInBowlTaskJokiRand(Task):
    """Task: Put the small yogurt in the red bowl."""
    contact_object_list = [
        "table", "bowl", "banana", "bagel_07", "coffee_can", "banana_01",
        "yogurt_cup", "coffee_pot", "ceramic_mug", "pitcher", "fork_big",
        "spoon_big", "apple_01", "orange2", "milk_carton",
        "orange_juice_carton", "bagel_01", "bagel_02", "plate_small",
        "plate_large"
    ]
    scene = import_scene("breakfast_table.usda", contact_object_list)
    terminations = Terminations
    events = JokiRandEvents
    instruction = {
        "default": "Put the small red yogurt in the red bowl",
        "vague": "Put the yogurt in the bowl",
        "specific": "Pick up the small red yogurt container and place it inside the red bowl",
    }
    episode_length_s: int = 40
    attributes = ['color', 'size']
    subtasks = [
        pick_and_place(
            object=["yogurt_cup"],
            container="bowl",
            logical="all",
            score=1.0
        )
    ]

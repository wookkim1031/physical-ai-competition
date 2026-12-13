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
            "asset_cfg": ['rubiks_cube', 'rubiks_cube_1', 'rubiks_cube_2', 'grey_bin', 'lizard_figurine', 'birdhouse', 'yellow_block', 'red_block', 'green_block', 'blue_block', 'lizard_figurine_01'],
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
            "object": [
                "rubiks_cube", "rubiks_cube_1", "rubiks_cube_2",
                "lizard_figurine",
                "yellow_block", "red_block", "green_block", "blue_block",
                "lizard_figurine_01"
            ],
            "container": "grey_bin",
            "logical": "all",
            "require_gripper_detached": True
        },
    )


@dataclass
class CleanUpToysTaskJokiRand(Task):
    """Task: Clean up all the toys."""
    contact_object_list = [
        "table", "rubiks_cube", "rubiks_cube_1", "rubiks_cube_2",
        "grey_bin", "lizard_figurine", "birdhouse", "yellow_block",
        "red_block", "green_block", "blue_block", "lizard_figurine_01"
    ]
    scene = import_scene("toys_cleanup.usda", contact_object_list)
    terminations = Terminations
    events = JokiRandEvents
    instruction = {
        "default": "Clean up all the smaller toys and leave the birdhouse on the table",
        "vague": "Clean up everything except the birdhouse",
        "specific": "Pick up every toy object (rubiks cube, lizard figurines, colored blocks) from the table and place them all into the bin. Please ignore the birdhouse and don't touch it.",
    }
    episode_length_s: int = 300
    attributes = ['sorting', 'semantics']
    subtasks = [
        pick_and_place(
            object=[
                "rubiks_cube", "rubiks_cube_1", "rubiks_cube_2",
                "lizard_figurine",
                "yellow_block", "red_block", "green_block", "blue_block",
                "lizard_figurine_01"
            ],
            container="grey_bin",
            logical="all",
            score=1.0
        )
    ]

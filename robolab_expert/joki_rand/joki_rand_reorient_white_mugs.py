# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from functools import partial

import isaaclab.envs.mdp as mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from robolab.core.scenes.utils import import_scene
from robolab.core.task.conditionals import object_grabbed, object_upright
from robolab.core.task.subtask import Subtask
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
            "asset_cfg": ['red_mug', 'bowl', 'ceramic_mug', 'upright_white_mug', 'sideways_white_mug', 'cordless_drill', 'measuring_cup'],
            "reset_to_default_otherwise": True,
            "use_collision_check": True,
        },
    )


@configclass
class ReorientWhiteMugsTerminations:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(func=object_upright, params={"object": ["upright_white_mug", "sideways_white_mug"], "up_axis": "z", "logical": "all", "require_gripper_detached": True})

@dataclass
class ReorientWhiteMugsTaskJokiRand(Task):
    contact_object_list = ["red_mug", "bowl", "ceramic_mug", "upright_white_mug", "sideways_white_mug", "cordless_drill", "measuring_cup", "table"]
    scene = import_scene("mugs4_measuringcup_drill_bowl_v2.usda", contact_object_list)
    terminations = ReorientWhiteMugsTerminations
    events = JokiRandEvents
    instruction = {
        "default": "Make sure all the white mugs are upright so that the opening is facing upwards.",
        "vague": "Fix the cups",
        "specific": "For each white mug that is tipped over or upside down, rotate it so the opening faces straight up",
    }
    episode_length_s: int = 60
    attributes = ['reorientation', 'color']
    subtasks = [
        Subtask(
            name="reorient_white_mugs",
            conditions={
                "reorienting_sideways_white_mug": [
                    partial(object_grabbed, object="sideways_white_mug"),
                    partial(object_upright, object="sideways_white_mug", require_gripper_detached=True),
                ],
            },
            logical="all",
            score=1.0
        )
    ]

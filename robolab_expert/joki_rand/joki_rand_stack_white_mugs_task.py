# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from functools import partial

import isaaclab.envs.mdp as mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from robolab.core.scenes.utils import import_scene
from robolab.core.task.conditionals import object_grabbed, stacked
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
class StackWhiteMugsTerminations:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(func=stacked, params={"objects": ["sideways_white_mug", "upright_white_mug"], "order": "None"})

@dataclass
class StackWhiteMugsTaskJokiRand(Task):
    contact_object_list = ["red_mug", "bowl", "ceramic_mug", "upright_white_mug", "sideways_white_mug", "cordless_drill", "measuring_cup", "table"]
    scene = import_scene("mugs4_measuringcup_drill_bowl.usda", contact_object_list)
    terminations = StackWhiteMugsTerminations
    events = JokiRandEvents
    instruction = {
        "default": "Stack the white mugs on top of each other.",
        "vague": "Stack the white mugs ",
        "specific": "Take a white mug and place it on top of the other white mug",
    }
    episode_length_s: int = 60
    attributes = ['stacking', 'color']
    subtasks = [
        Subtask(
            name="stack_white_mugs",
            conditions=[
                    partial(object_grabbed, object="sideways_white_mug"),
                    partial(stacked, objects=["sideways_white_mug", "upright_white_mug"], order="None"),
            ],
            logical="all",
            score=1.0
            )
    ]

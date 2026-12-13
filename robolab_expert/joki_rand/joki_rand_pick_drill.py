# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from functools import partial

import isaaclab.envs.mdp as mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from robolab.core.scenes.utils import import_scene
from robolab.core.task.conditionals import object_grabbed, object_picked_up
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
class PickDrillTerminations:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(func=object_picked_up, params={"object": "cordless_drill", "surface": "table", "distance": 0.03})

@dataclass
class PickDrillTaskJokiRand(Task):
    contact_object_list = ["red_mug", "bowl", "ceramic_mug", "upright_white_mug", "sideways_white_mug", "cordless_drill", "measuring_cup", "table"]
    scene = import_scene("mugs4_measuringcup_drill_bowl.usda", contact_object_list)
    terminations = PickDrillTerminations
    events = JokiRandEvents
    instruction = {
        "default": "Pick up the cordless drill.",
        "vague": "Get the drill",
        "specific": "Pick up the orange cordless electric drill and lift it off the table",
    }
    episode_length_s: int = 40
    attributes = ['semantics']
    subtasks = [
        Subtask(
            name="pick_drill",
            conditions=partial(object_grabbed, object="cordless_drill"),
            logical="all",
            score=1.0)
    ]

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
            "asset_cfg": ['lemon_01', 'lemon_02', 'lime01', 'lime01_01', 'orange_01', 'orange_02', 'pomegranate01', 'pumpkinlarge', 'pumpkinsmall', 'red_onion', 'whitepackerbottle_a01', 'avocado01', 'crabbypenholder', 'milkjug_a01', 'serving_bowl', 'utilityjug_a03', 'right_bin'],
            "reset_to_default_otherwise": True,
            "use_collision_check": True,
        },
    )


@configclass
class ClutterPlasticTerminations:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(func=object_in_container, params={"object": [ "whitepackerbottle_a01", "milkjug_a01","utilityjug_a03"], "container": "right_bin", "logical": "all", "require_gripper_detached": True})

@dataclass
class ClutterPlasticTaskJokiRand(Task):
    contact_object_list = ["lemon_01", "lemon_02", "lime01", "lime01_01", "orange_01", "orange_02", "pomegranate01", "pumpkinlarge", "pumpkinsmall", "red_onion", "whitepackerbottle_a01", "avocado01", "crabbypenholder", "milkjug_a01", "serving_bowl", "utilityjug_a03", "right_bin", "table"]
    scene = import_scene("clutter_fruit_bottle_bluebin.usda", contact_object_list)
    terminations = ClutterPlasticTerminations
    events = JokiRandEvents
    instruction = {
        "default": "Put all plastic bottles away in the bin",
        "vague": "Clean up all the bottles",
        "specific": "Pick up all three plastic bottles (milk jug, utility jug, and plastic bottle) from the table and place them into the bin",
    }
    episode_length_s: int = 180
    attributes = ['semantics']
    subtasks = [
        pick_and_place(
            object=[ "whitepackerbottle_a01",  "milkjug_a01", "utilityjug_a03"],
            container="right_bin",
            logical="all",
            score=1.0
        )
    ]

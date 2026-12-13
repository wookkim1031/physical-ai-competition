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
            "asset_cfg": ['grey_bin', 'mug', 'mustard', 'bowl', 'ranch_dressing', 'bbq_sauce_bottle', 'oatmeal_raisin_cookies', 'canned_tuna', 'soft_scrub', 'wood_block', 'coffee_pot', 'bbq_sauce_bottle_01'],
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
            "object": "coffee_pot",
            "container": "grey_bin",
            "require_gripper_detached": True
        },
    )


@dataclass
class CoffeePotInBinTaskJokiRand(Task):
    contact_object_list = [
        "grey_bin", "mug", "mustard", "bowl", "ranch_dressing",
        "bbq_sauce_bottle", "oatmeal_raisin_cookies", "canned_tuna",
        "soft_scrub", "wood_block", "coffee_pot", "bbq_sauce_bottle_01", "table"
    ]
    scene = import_scene("bin_condiments.usda", contact_object_list)
    terminations = Terminations
    events = JokiRandEvents
    instruction = {
        "default": "Put the coffee pot in the grey bin",
        "vague": "Put away the coffee pot",
        "specific": "Pick up the black speckled coffee pot and place it inside the grey bin",
    }
    episode_length_s: int = 60
    attributes = ['semantics']
    subtasks = [
        pick_and_place(
            object=["coffee_pot"],
            container="grey_bin",
            logical="all",
            score=1.0
        )
    ]

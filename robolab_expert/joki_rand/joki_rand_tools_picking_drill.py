# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import isaaclab.envs.mdp as mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from robolab.core.scenes.utils import import_scene
from robolab.core.task.conditionals import object_outside_of_and_on_surface, pick_and_place_on_surface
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
            "asset_cfg": ['clamp', 'cordless_drill', 'spring_clamp', 'husky_hammer', 'blue_hammer', 'red_hammer', 'wood_hammer', 'left_bin', 'center_bin', 'right_bin', 'clamp_01'],
            "reset_to_default_otherwise": True,
            "use_collision_check": True,
        },
    )


@configclass
class ToolsPickingDrillTerminations:
    """Termination configuration for drill picking task."""
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(
        func=object_outside_of_and_on_surface,
        params={"object": ["cordless_drill"], "container": "left_bin", "surface": "table", "logical": "all", "tolerance": 0.0, "require_gripper_detached": True}
    )

@dataclass
class ToolsPickingDrillTaskJokiRand(Task):
    contact_object_list = ["table", "clamp", "cordless_drill", "spring_clamp", "husky_hammer", "blue_hammer", "red_hammer", "wood_hammer", "left_bin", "center_bin", "right_bin", "clamp_01"]
    scene = import_scene("tools_picking.usda", contact_object_list)
    terminations = ToolsPickingDrillTerminations
    events = JokiRandEvents
    instruction = {
        "default": "Select the cordless drill and put it on the table",
        "vague": "Get the drill",
        "specific": "Pick up the cordless electric drill and place it on the table surface",
    }
    episode_length_s: int = 60
    attributes = ['spatial', 'semantics']

    subtasks = [
        pick_and_place_on_surface(
            object=["cordless_drill"],
            surface="table",
            logical="all",
            score=1.0
        )
    ]

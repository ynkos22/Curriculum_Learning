"""Task registry and metadata for the Method A Franka Emika Panda benchmark."""

from __future__ import annotations

from typing import Any, Dict

from curriculum_learning.tasks.custom_panda_base import (
    MethodACustomPandaEnv,
    resolve_impl,
)
from curriculum_learning.tasks.open_drawer import OpenDrawer
from curriculum_learning.tasks.pick_place_cube_6dof import PickPlaceCube6DoF
from curriculum_learning.tasks.push_cube_short import PushCubeShort
from curriculum_learning.tasks.sort_two_cubes import SortTwoCubes
from curriculum_learning.tasks.stack_two_cubes import StackTwoCubes
from curriculum_learning.tasks import (
    family_articulated,
    family_multi_object,
    family_multi_stage,
    family_pick_place,
    family_precision,
    family_push_roll,
    family_reorient,
)

_FAMILY_MODULES = (
    family_push_roll,      # Tasks #2-#8
    family_reorient,       # Tasks #9-#13
    family_pick_place,     # Tasks #14-#15, #17-#22
    family_precision,      # Tasks #23-#30
    family_articulated,    # Tasks #31-#34, #36-#38
    family_multi_object,   # Tasks #40-#41, #43-#44
    family_multi_stage,    # Tasks #45-#50
)

TASK_REGISTRY: Dict[str, type] = {
    "PushCubeShort": PushCubeShort,
    "PickPlaceCube6DoF": PickPlaceCube6DoF,
    "OpenDrawer": OpenDrawer,
    "SortTwoCubes": SortTwoCubes,
    "StackTwoCubes": StackTwoCubes,
}

TASK_METADATA: Dict[str, Dict[str, Any]] = {
    "PushCubeShort": {
        "task_id": 1,
        "task_name": "PushCubeShort",
        "skill_family": "non_prehensile_push",
        "num_entities": 1,
        "est_difficulty": 1,
        "stars": "★",
        "description": "Push a cube 10 cm straight ahead (+x) on the table.",
    },
    "PickPlaceCube6DoF": {
        "task_id": 16,
        "task_name": "PickPlaceCube6DoF",
        "skill_family": "prehensile_pick_place",
        "num_entities": 1,
        "est_difficulty": 4,
        "stars": "★★★★",
        "description": "Pick a cube with random yaw and place it at a 3D aerial target pose (position + 3D orientation).",
    },
    "OpenDrawer": {
        "task_id": 35,
        "task_name": "OpenDrawer",
        "skill_family": "articulated_mechanisms",
        "num_entities": 1,
        "est_difficulty": 3,
        "stars": "★★★",
        "description": "Grasp an articulated cabinet drawer handle and pull it open along -x to a randomized target.",
    },
    "SortTwoCubes": {
        "task_id": 39,
        "task_name": "SortTwoCubes",
        "skill_family": "multi_object_compositional",
        "num_entities": 2,
        "est_difficulty": 3,
        "stars": "★★★",
        "description": "Move box_a (green) to Pad A and box_b (blue) to Pad B on the table.",
    },
    "StackTwoCubes": {
        "task_id": 42,
        "task_name": "StackTwoCubes",
        "skill_family": "multi_object_compositional",
        "num_entities": 2,
        "est_difficulty": 4,
        "stars": "★★★★",
        "description": "Move box_a onto a randomized target pad and stack box_b directly on top of it.",
    },
}


# Merge the 7 skill-family modules (45 tasks) into the registry -> 50 tasks.
for _module in _FAMILY_MODULES:
    for _name, _cls in _module.FAMILY_TASKS.items():
        if _name in TASK_REGISTRY:
            raise ValueError(f"Duplicate task name '{_name}' in {_module.__name__}")
        TASK_REGISTRY[_name] = _cls
        TASK_METADATA[_name] = _module.FAMILY_METADATA[_name]

# Order both dicts by task_id (1..50).
TASK_REGISTRY = dict(
    sorted(TASK_REGISTRY.items(), key=lambda kv: TASK_METADATA[kv[0]]["task_id"])
)
TASK_METADATA = {name: TASK_METADATA[name] for name in TASK_REGISTRY}


def make_task(task_name: str, impl: str = "auto", **kwargs):
    """Instantiate a Method A task by name."""
    if task_name not in TASK_REGISTRY:
        available = ", ".join(sorted(TASK_REGISTRY.keys()))
        raise KeyError(f"Unknown task '{task_name}'. Available tasks: {available}")
    return TASK_REGISTRY[task_name](impl=impl, **kwargs)


__all__ = [
    "MethodACustomPandaEnv",
    "OpenDrawer",
    "PickPlaceCube6DoF",
    "PushCubeShort",
    "SortTwoCubes",
    "StackTwoCubes",
    "TASK_METADATA",
    "TASK_REGISTRY",
    "make_task",
    "resolve_impl",
]

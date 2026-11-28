"""Task registry for the 50-task Method A Franka Emika Panda benchmark."""

from curriculum_learning.tasks.push_cube_short import PushCubeShort

TASK_REGISTRY = {
    "PushCubeShort": PushCubeShort,
}


def make_task(task_name: str, **kwargs):
    """Instantiate a Method A task by name."""
    if task_name not in TASK_REGISTRY:
        available = ", ".join(sorted(TASK_REGISTRY.keys()))
        raise KeyError(f"Unknown task '{task_name}'. Available tasks: {available}")
    return TASK_REGISTRY[task_name](**kwargs)


__all__ = ["TASK_REGISTRY", "PushCubeShort", "make_task"]

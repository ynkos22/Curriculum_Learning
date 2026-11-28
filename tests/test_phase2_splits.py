"""Regression tests for locked Phase 2 systematic task splits."""

from curriculum_learning.phase2_splits import (
    CURRICULUM_STAGES,
    HELD_OUT_ALL,
    HELD_OUT_LEARNABLE,
    HELD_OUT_ULTRA_HARD,
    PRETRAIN_POOLS,
    RESERVE_BAND4_TASKS,
    get_pretrain_tasks,
    validate_splits,
)


def test_phase2_splits_valid_and_zero_leakage():
    validate_splits()
    assert len(PRETRAIN_POOLS) == 6
    assert len(HELD_OUT_LEARNABLE) == 8
    assert len(HELD_OUT_ULTRA_HARD) == 6
    assert len(HELD_OUT_ALL) == 14
    assert len(RESERVE_BAND4_TASKS) == 12
    assert len(CURRICULUM_STAGES) == 3


def test_get_pretrain_tasks_returns_copy():
    for cond in PRETRAIN_POOLS:
        tasks = get_pretrain_tasks(cond)
        assert len(tasks) == 6
        assert tasks == list(PRETRAIN_POOLS[cond])

"""Unit tests for EMBC Phase 3 (Step 2) sealed confirmatory NeuroMotion suite."""

from __future__ import annotations

from benchmarks.pareto_mc import embc_neuromotion as nm
from benchmarks.pareto_mc.embc_velocity_confirm import (
    ARM_FAMILIES,
    STEP2_SUBJECTS,
    _confirmatory_effect_table,
    all_step2_cases,
)


def test_step2_subjects_strictly_disjoint_from_phase2():
    p2_names = {s for s, _ in nm.CONFIRMATORY_SUBJECTS}
    p2_seeds = {seed for _, seed in nm.CONFIRMATORY_SUBJECTS}
    s2_names = {s for s, _ in STEP2_SUBJECTS}
    s2_seeds = {seed for _, seed in STEP2_SUBJECTS}
    assert len(s2_names) == 3
    assert len(s2_seeds) == 3
    assert p2_names.isdisjoint(s2_names)
    assert p2_seeds.isdisjoint(s2_seeds)
    assert len(all_step2_cases()) == 24


def test_confirmatory_effect_table_weights_sum_to_zero():
    table = _confirmatory_effect_table()
    required = {
        "setrec_vel_vs_pareto",
        "setrec_vel_vs_l2",
        "setrec_vel_vs_p3_nomem",
        "setrec_vel_vs_setrec24_ctrl",
        "setrec24_ctrl_vs_p3_nomem",
        "p3_nomem_vs_l2",
        "l2_vs_pareto",
    }
    assert required.issubset(table)
    for name, weights in table.items():
        assert abs(sum(weights.values())) < 1e-9, f"Unbalanced contrast: {name}"
    assert ARM_FAMILIES == ("pareto", "l2", "p3_nomem", "setrec24_ctrl", "setrec_vel")

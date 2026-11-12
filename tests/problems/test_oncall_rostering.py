import dataclasses

import pytest

from or_verify.problems import oncall_rostering as oc


def test_rest_window_from_hours() -> None:
    inst = oc.example()
    assert dataclasses.replace(inst, min_rest_hours=11).rest_window == 3
    assert dataclasses.replace(inst, min_rest_hours=16).rest_window == 3
    assert dataclasses.replace(inst, min_rest_hours=17).rest_window == 4


@pytest.mark.parametrize("fairness", ["minmax", "l1", "lexicographic"])
def test_example_has_forced_worst_deviation(fairness: oc.Fairness) -> None:
    inst = oc.example()
    sol = oc.solve(inst, fairness)
    assert oc.check(inst, sol) == []
    assert sol.proven_optimal
    assert sorted(sol.load.values()) == [4, 4, 6]
    assert sol.max_deviation == pytest.approx(6 - 14 / 3)


def test_synthetic_run_is_feasible_and_lexicographic_dominates() -> None:
    inst = oc.synthetic_run(seed=0)
    minmax = oc.solve(inst, "minmax", time_limit=20)
    lexi = oc.solve(inst, "lexicographic", time_limit=20)
    for sol in (minmax, lexi):
        assert oc.check(inst, sol) == []
    # Stage two of lexicographic may not raise the worst case found in stage one.
    assert lexi.max_deviation <= minmax.max_deviation + 1e-9
    assert lexi.total_deviation <= minmax.total_deviation + 1e-9


def test_check_detects_short_rest() -> None:
    inst = oc.example()
    sol = oc.solve(inst)
    assignment = dict(sol.assignment)
    assignment[1, "shift_leader"] = assignment[0, "shift_leader"]  # back-to-back shifts
    bad = dataclasses.replace(sol, assignment=assignment)
    assert any("rest" in e for e in oc.check(inst, bad))

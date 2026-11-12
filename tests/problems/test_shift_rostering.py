import dataclasses

from or_verify.problems import shift_rostering as sr


def test_example_is_fully_covered_with_all_requests_granted() -> None:
    inst = sr.example()
    sol = sr.solve(inst)
    assert sr.check(inst, sol) == []
    assert sol.objective == 0
    assert sol.shift_of[0, 0] is None


def test_understaffed_example_reports_minimum_shortfall() -> None:
    inst = sr.understaffed_example()
    sol = sr.solve(inst)
    assert sr.check(inst, sol) == []
    assert sum(sol.shortfall.values()) == 3
    assert sol.objective == 3 * inst.shortfall_penalty


def test_coverage_beats_requests() -> None:
    # Everyone asks for day 0 off, but day 0 needs two people: coverage must win, and
    # exactly two requests (the cheapest way to cover) are refused.
    base = sr.example()
    requests = {(e, 0, s): 1 for e in range(3) for s in range(2)}
    inst = dataclasses.replace(base, requests=requests)
    sol = sr.solve(inst)
    assert sr.check(inst, sol) == []
    assert sol.shortfall == {}
    assert len(sol.violated_requests) == 2


def test_rest_rule_is_enforced() -> None:
    # One person, two days: with night->day forbidden they cannot cover night then day.
    inst = sr.Instance(
        n_employees=1,
        n_days=2,
        shifts=["day", "night"],
        demand=[[0, 1], [1, 0]],
        min_shifts=0,
        max_shifts=2,
        max_consecutive=2,
        forbidden_transitions=[(1, 0)],
    )
    sol = sr.solve(inst)
    assert sr.check(inst, sol) == []
    assert sum(sol.shortfall.values()) == 1

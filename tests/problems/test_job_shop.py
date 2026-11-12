from or_verify.problems import job_shop as js


def test_example_optimum() -> None:
    inst = js.example()
    assert js.lower_bound(inst) == 10
    for sol in (js.solve(inst), js.solve_milp(inst)):
        assert js.check(inst, sol) == []
        assert sol.proven_optimal
        assert sol.makespan == 11


def test_ft06_reaches_published_optimum() -> None:
    inst = js.ft06()
    sol = js.solve(inst)
    assert js.check(inst, sol) == []
    assert sol.proven_optimal
    assert sol.makespan == 55


def test_check_detects_machine_overlap() -> None:
    inst = js.example()
    sol = js.solve(inst)
    # Put every operation at its earliest job-feasible time, ignoring machines.
    start, t = {}, 0
    for j, job in enumerate(inst.jobs):
        t = 0
        for k, (_, p) in enumerate(job):
            start[j, k] = t
            t += p
    bad = js.Solution(start=start, makespan=7, proven_optimal=False, seconds=0.0)
    assert any("overlap" in e for e in js.check(inst, bad))
    assert sol.makespan > bad.makespan  # sanity: the relaxation is infeasible, not better


def test_disjunctive_milp_also_solves_ft06() -> None:
    inst = js.ft06()
    sol = js.solve_milp(inst, time_limit=60)
    assert js.check(inst, sol) == []
    assert sol.proven_optimal
    assert sol.makespan == 55

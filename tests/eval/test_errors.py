import pytest

from or_verify.eval.errors import CATEGORIES, PITFALLS, classify, tally

TRACEBACK = """Traceback (most recent call last):
  File "/opt/runner.py", line 38, in main
    exec(compile(code, "<program>", "exec"), {{"__name__": "__main__"}})
  File "<program>", line 8, in <module>
{last}
"""

# Final lines as Pyomo/Python print them (taken from real samples).
CASES = [
    (
        "ValueError: Duplicate initialization: Var() only accepts one of 'domain=' 'within='",
        "var_domain_twice",
    ),
    (
        "ValueError: Constraint 'c' encountered a strict inequality expression ('>' or '<').",
        "strict_inequality",
    ),
    (
        "RuntimeError: A feasible solution was not found, so no solution can be loaded. If "
        "using the appsi.solvers.Highs interface, you can set opt.config.load_solutions=False",
        "no_solution_loaded",
    ),
    (
        "pyomo.contrib.appsi.solvers.highs.DegreeError: Highs interface does not support "
        "expressions of degree None",
        "nonlinear_model",
    ),
    ("TypeError: Object of type LinearExpression is not JSON serializable", "expression_printed"),
    ("KeyError: \"Index '3' is not valid for indexed component 'x'\"", "invalid_component_index"),
    (
        "ValueError: Attempting to declare a block component using the name of a reserved "
        "attribute:\n\tactive",
        "reserved_name",
    ),
    ("NameError: name 'ContinuousVariable' is not defined", "name_error"),
    ("AttributeError: module 'pyomo.environ' has no attribute 'Foo'", "attribute_error"),
    ("KeyError: (1, 2)", "key_error"),
    ("ModuleNotFoundError: No module named 'cplex'", "missing_module"),
    ("RecursionError: maximum recursion depth exceeded", "other"),
]


@pytest.mark.parametrize(("last", "expected"), CASES)
def test_classify(last: str, expected: str) -> None:
    assert classify(TRACEBACK.format(last=last)) == expected


def test_multiline_message_uses_its_header_line() -> None:
    # Pyomo's message runs on for ten lines; the exception header is not the last line.
    stderr = TRACEBACK.format(
        last="pyomo.common.errors.PyomoException: Cannot convert non-constant Pyomo "
        "expression (100  <=  mangos) to bool.\nThis error is usually caused by ...\n"
        "would both cause this exception."
    )
    assert classify(stderr) == "expression_as_bool"


def test_generic_type_is_the_last_exception() -> None:
    # "During handling of the above exception, another exception occurred": the last wins.
    stderr = "KeyError: 'a'\n\nDuring handling ...\nTraceback ...\nNameError: name 'b'"
    assert classify(stderr) == "name_error"


def test_no_traceback() -> None:
    assert classify("") == "no_traceback"
    assert classify("solver log line\nanother line\n") == "no_traceback"


def test_tally_lists_every_category() -> None:
    counts = tally([TRACEBACK.format(last=CASES[0][0]), ""])
    assert set(counts) == set(CATEGORIES)
    assert counts["var_domain_twice"] == 1
    assert counts["no_traceback"] == 1
    assert sum(counts.values()) == 2


def test_categories_are_unique_and_cover_pitfalls() -> None:
    assert len(CATEGORIES) == len(set(CATEGORIES))
    assert {p.name for p in PITFALLS} <= set(CATEGORIES)

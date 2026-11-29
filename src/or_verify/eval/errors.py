"""Sort runtime errors into named causes, from the stderr the sandbox captured.

``scoring.py`` says *that* a program crashed (``runtime_error``); this module says
*why*, so that a change in the error profile (after training, or with another prompt)
can be measured instead of read off a few examples. It looks only at text, after the
fact, and never runs anything.

Classification, first match wins:

1. Known modelling-library pitfalls, recognised by their exact error message. These are
   the habits worth fixing in a prompt, a repair pass or training data.
2. Otherwise the type of the final exception (``NameError``, ``KeyError``, ...).
3. ``no_traceback`` if stderr holds no exception at all (e.g. ``sys.exit(1)``), and
   ``other`` for any remaining exception type.

The stored stderr is a tail (``run.TAIL_CHARS``), so the start of a long traceback may
be missing; the final exception line, which is all this needs, is always kept.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Pitfall:
    name: str
    pattern: re.Pattern[str]
    meaning: str


PITFALLS = (
    Pitfall(
        "var_domain_twice",
        re.compile(r"Duplicate initialization: Var\(\) only accepts one of"),
        "Var(within=X, domain=X): two names for the same argument",
    ),
    Pitfall(
        "strict_inequality",
        re.compile(r"encountered a strict inequality expression"),
        "a > b in a constraint: LP/MILP feasible sets must be closed",
    ),
    Pitfall(
        "no_solution_loaded",
        re.compile(r"no solution can be loaded|No Solution Found|no feasible solution", re.I),
        "solver found no solution (infeasible or failed model) and the program read it anyway",
    ),
    Pitfall(
        "expression_as_bool",
        re.compile(r"Cannot convert non-constant Pyomo expression .* to bool"),
        "a variable used in an if/in/== test while building the model",
    ),
    Pitfall(
        "nonlinear_model",
        re.compile(r"DegreeError|does not support expressions of degree"),
        "products of variables (or similar) sent to a linear solver interface",
    ),
    Pitfall(
        "expression_printed",
        re.compile(r"Object of type \w*(Expression|Var|Param)\w* is not JSON serializable"),
        "a model expression printed where its numeric value was meant (value() missing)",
    ),
    Pitfall(
        "set_dimension",
        re.compile(r"is not valid for Set \w+ which has dimen=|Cannot create a Set from data"),
        "Pyomo Set built from data of the wrong shape",
    ),
    Pitfall(
        "invalid_component_index",
        re.compile(r"is not valid for indexed component"),
        "a Pyomo component indexed with a key outside its index set",
    ),
    Pitfall(
        "abstract_component",
        re.compile(r"before it has been constructed"),
        "AbstractModel components used without creating an instance",
    ),
    Pitfall(
        "reserved_name",
        re.compile(r"using the name of a reserved attribute"),
        "a model component named like a built-in attribute (e.g. model.active)",
    ),
)

# Exception types reported as their own category when no pitfall matches.
GENERIC = {
    "NameError": "name_error",
    "AttributeError": "attribute_error",
    "KeyError": "key_error",
    "IndexError": "index_error",
    "TypeError": "type_error",
    "ValueError": "value_error",
    "ZeroDivisionError": "zero_division",
    "ModuleNotFoundError": "missing_module",
    "ImportError": "missing_module",
}

CATEGORIES = (
    *(p.name for p in PITFALLS),
    *dict.fromkeys(GENERIC.values()),
    "other",
    "no_traceback",
)

# The final exception line: a (possibly dotted) class name ending in Error/Exception, then
# ":" or end of line, e.g. "pyomo.common.errors.PyomoException: Cannot convert ...".
_EXCEPTION = re.compile(r"^(?:[A-Za-z_]\w*\.)*([A-Za-z_]\w*(?:Error|Exception))(?::|$)", re.M)


def classify(stderr: str) -> str:
    """The category of a crashed program's error, one of ``CATEGORIES``."""
    for pitfall in PITFALLS:
        if pitfall.pattern.search(stderr):
            return pitfall.name
    headers = _EXCEPTION.findall(stderr)
    if not headers:
        return "no_traceback"
    return GENERIC.get(headers[-1], "other")


def tally(stderrs: Iterable[str]) -> dict[str, int]:
    """Count of each category (every category present, zeros included)."""
    counts = dict.fromkeys(CATEGORIES, 0)
    for stderr in stderrs:
        counts[classify(stderr)] += 1
    return counts

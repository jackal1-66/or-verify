"""Static checks for modelling mistakes that do not crash the program.

``errors.py`` explains crashes from stderr. Some mistakes leave no trace there and only
make the answer wrong. The commonest is assigning a Pyomo component to the same
attribute on every pass of a loop::

    for r in resources:
        model.capacity = Constraint(expr=... <= capacity[r])

Each assignment replaces the previous component, so the model keeps only the last
constraint. Pyomo does warn ("Implicitly replacing the Component attribute"), but it
prints the warning on stdout, which the harness parses for the answer and does not
store. The check therefore reads the program's source code instead. It never runs it.

``scripts/repair_loop_constraints.py`` finds and rewrites the same pattern to measure
what it costs on multi-instance runs. This module only detects it, with tests, so that
any run (benchmark or multi-instance) can be counted (``scripts/replaced_components.py``).

``declares_integers`` is a plain textual check, used to see whether a model treats
quantities such as "how many pills" as integers.
"""

import ast
import re

# Integer declarations across the libraries the sandbox offers.
INTEGER = re.compile(
    r"Integers|Binary|LpInteger|cat\s*=\s*['\"](Integer|Binary)|GRB\.INTEGER|GRB\.BINARY"
    r"|IntVar|NewIntVar|is_integer\s*=\s*True|integrality",
)

# Pyomo component classes whose re-assignment in a loop drops the earlier instances.
COMPONENTS = frozenset(
    {"Block", "Constraint", "ConstraintList", "Expression", "Objective", "Param", "Set", "Var"}
)
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)


def _component_call(node: ast.expr) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
    return name in COMPONENTS


def _in_loop_body(loop: ast.For | ast.AsyncFor | ast.While) -> list[ast.stmt]:
    """Statements run on every pass: the body, not ``else``, not nested definitions."""
    found: list[ast.stmt] = []
    todo: list[ast.AST] = list(loop.body)
    while todo:
        node = todo.pop()
        if isinstance(node, _SCOPES):
            continue  # a function defined in a loop runs later, if at all
        if isinstance(node, ast.stmt):
            found.append(node)
        todo.extend(ast.iter_child_nodes(node))
    return found


def replaced_components(code: str) -> list[str]:
    """Attribute names a Pyomo component is assigned to inside a loop, in source order.

    ``model.c[i] = ...`` (an indexed item) and ``setattr(model, f"c_{i}", ...)`` (a new
    name each pass) are fine and are not reported. Returns [] for code that does not parse.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    names: dict[tuple[int, int], str] = {}
    for loop in ast.walk(tree):
        if not isinstance(loop, ast.For | ast.AsyncFor | ast.While):
            continue
        for stmt in _in_loop_body(loop):
            if isinstance(stmt, ast.Assign):
                targets, value = stmt.targets, stmt.value
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                targets, value = [stmt.target], stmt.value
            else:
                continue
            if not _component_call(value):
                continue
            for target in targets:
                if isinstance(target, ast.Attribute):
                    names[(target.lineno, target.col_offset)] = target.attr
    return [names[pos] for pos in sorted(names)]


def declares_integers(code: str) -> bool:
    """Whether the program declares any integer or binary variable (textual check)."""
    return bool(INTEGER.search(code))

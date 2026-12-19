"""Static checks for modelling mistakes that do not crash the program.

``errors.py`` explains crashes from stderr. Some mistakes leave no trace there and only
make the answer wrong. The commonest is assigning a Pyomo component to an attribute that
already holds one, most often on every pass of a loop::

    for r in resources:
        model.capacity = Constraint(expr=... <= capacity[r])

Each assignment replaces the previous component, so the model keeps only the last
constraint. The same happens with the assignment written out twice in a row. Pyomo
warns ("Implicitly replacing the Component attribute") on stdout. Benchmark runs keep a
tail of stdout, so the warning can be found there, unless the output was long.
Multi-instance runs stored no stdout before this check existed. The check reads the
program's source code instead, and never runs it. On benchmark programs that ran to
the end it agrees with Pyomo's warning in almost every case
(``scripts/replaced_components.py`` prints the comparison).

``scripts/repair_loop_constraints.py`` rewrites the loop form of the pattern to measure
what it costs on multi-instance runs, using the same component names.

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

# Pyomo component classes: assigning one to an attribute that holds one replaces it.
COMPONENTS = frozenset(
    {
        "Block",
        "Constraint",
        "ConstraintList",
        "Expression",
        "Objective",
        "Param",
        "RangeSet",
        "Set",
        "Var",
    }
)
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
_LOOPS = (ast.For, ast.AsyncFor, ast.While)


def component_kind(node: ast.expr) -> str | None:
    """The component class a call creates (``Constraint``, ``pyo.Var``, ...), else None."""
    if not isinstance(node, ast.Call):
        return None
    func = node.func
    name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
    return name if name in COMPONENTS else None


def _component_targets(stmt: ast.stmt) -> list[ast.Attribute]:
    """``obj.name`` targets that a statement assigns a new component to."""
    if isinstance(stmt, ast.Assign):
        targets, value = stmt.targets, stmt.value
    elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
        targets, value = [stmt.target], stmt.value
    else:
        return []
    if component_kind(value) is None:
        return []
    return [t for t in targets if isinstance(t, ast.Attribute)]


def _assigned_names(stmt: ast.stmt) -> set[str]:
    """Plain names a statement (re)binds at its own level, e.g. ``model = ...``."""
    if isinstance(stmt, ast.Assign):
        targets = stmt.targets
    elif isinstance(stmt, ast.AnnAssign | ast.AugAssign):
        targets = [stmt.target]
    else:
        return set()
    return {t.id for t in targets if isinstance(t, ast.Name)}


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


def _statement_lists(tree: ast.AST) -> list[list[ast.stmt]]:
    """Every block of statements that run one after another (bodies, branches, ...)."""
    blocks = []
    for node in ast.walk(tree):
        for value in vars(node).values():
            if isinstance(value, list) and value and isinstance(value[0], ast.stmt):
                blocks.append(value)
    return blocks


def replaced_components(code: str) -> list[str]:
    """Attribute names whose Pyomo component is replaced, in source order.

    Two forms are reported: an assignment inside a loop, and a second assignment to the
    same ``obj.name`` later in the same block. Assignments in alternative branches
    (``if``/``else``), ``model.c[i] = ...`` (an indexed item) and
    ``setattr(model, f"c_{i}", ...)`` (a new name each pass) are not reported. Returns []
    for code that does not parse.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    names: dict[tuple[int, int], str] = {}

    def report(target: ast.Attribute) -> None:
        names[(target.lineno, target.col_offset)] = target.attr

    for loop in ast.walk(tree):
        if isinstance(loop, _LOOPS):
            for stmt in _in_loop_body(loop):
                for target in _component_targets(stmt):
                    report(target)
    for block in _statement_lists(tree):
        seen: set[tuple[str, str]] = set()
        for stmt in block:
            for target in _component_targets(stmt):
                key = (ast.dump(target.value), target.attr)
                if key in seen:
                    report(target)
                seen.add(key)
            # `model = ConcreteModel()` again: later assignments go to a new object.
            rebound = {ast.dump(ast.Name(id=n, ctx=ast.Load())) for n in _assigned_names(stmt)}
            seen = {key for key in seen if key[0] not in rebound}
    return [names[pos] for pos in sorted(names)]


def declares_integers(code: str) -> bool:
    """Whether the program declares any integer or binary variable (textual check)."""
    return bool(INTEGER.search(code))

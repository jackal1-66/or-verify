"""Source-preserving repairs of two Pyomo habits, for building training data.

The measurement scripts (``scripts/repair_loop_constraints.py``,
``scripts/repair_infeasibility.py``) rewrite programs through the AST and add helper
code: fine for re-scoring, wrong for training, where the model would learn the helpers
and lose its comments. Here each repair edits only the lines of the statements it
fixes, with the idiom a person would write:

* **Constraints replaced in a loop.** ``obj.c = Constraint(expr=e)`` inside a loop becomes
  ``obj.c.add(e)``, with ``obj.c = ConstraintList()`` created once before the outermost
  loop. A ``ConstraintList()`` re-created inside a loop is moved there.
* **Reading a solution that does not exist.** ``r = opt.solve(m)`` becomes
  ``r = opt.solve(m, load_solutions=False)``, followed by loading the solution only if
  the solver found one. A status check the program already has then works.

``repair_duplicate_domain`` is a third, measurement-only repair, not part of
``repair_program``: ``Var(within=D, domain=D)`` raises in Pyomo, and the repair keeps
``domain=`` and drops ``within=``, which are synonyms.

A statement is left alone when the edit would not be safe as text: it shares its lines
with other code, or a constraint is built from ``rule=``. Repairs are not checked
here. Re-score the result before trusting it.
"""

import ast
import re
from dataclasses import dataclass

_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
_LOOPS = (ast.For, ast.AsyncFor, ast.While)


@dataclass(frozen=True)
class _Edit:
    start: int  # first line replaced (1-based); for an insertion, the line it goes before
    end: int  # last line replaced; start - 1 for a pure insertion
    lines: tuple[str, ...]


def _indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _owns_lines(stmt: ast.stmt, lines: list[str]) -> bool:
    """True if the statement is alone on its lines (comments after it are fine)."""
    assert stmt.end_lineno is not None and stmt.end_col_offset is not None
    before = lines[stmt.lineno - 1][: stmt.col_offset]
    after = lines[stmt.end_lineno - 1][stmt.end_col_offset :].strip()
    return not before.strip() and (not after or after.startswith("#"))


def _apply(code: str, edits: list[_Edit]) -> str:
    lines = code.splitlines()
    # Later edits first, so earlier line numbers stay valid; insertions before replacements
    # at the same line.
    for edit in sorted(edits, key=lambda e: (e.start, e.end), reverse=True):
        lines[edit.start - 1 : edit.end] = list(edit.lines)
    return "\n".join(lines) + ("\n" if code.endswith("\n") else "")


def _pyomo_prefix(tree: ast.Module) -> str | None:
    """How the program names pyomo.environ: "pyo." for ``import ... as pyo``, "" for ``*``."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "pyomo.environ":
                    return f"{alias.asname or alias.name}."
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "pyomo.environ"
            and any(alias.name in ("*", "TerminationCondition") for alias in node.names)
        ):
            return ""
    return None


def _top_loops(tree: ast.AST) -> list[ast.For | ast.AsyncFor | ast.While]:
    """Loops not nested in another loop of the same function."""
    found: list[ast.For | ast.AsyncFor | ast.While] = []

    def visit(node: ast.AST, in_loop: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, _SCOPES):
                visit(child, False)
            elif isinstance(child, _LOOPS):
                if not in_loop:
                    found.append(child)
                visit(child, True)
            else:
                visit(child, in_loop)

    visit(tree, False)
    return found


def _loop_statements(loop: ast.For | ast.AsyncFor | ast.While) -> list[ast.stmt]:
    found: list[ast.stmt] = []
    todo: list[ast.AST] = list(loop.body)
    while todo:
        node = todo.pop()
        if isinstance(node, _SCOPES):
            continue
        if isinstance(node, ast.stmt):
            found.append(node)
        todo.extend(ast.iter_child_nodes(node))
    return sorted(found, key=lambda s: s.lineno)


def _constraint_call(value: ast.expr) -> tuple[str, ast.Call] | None:
    if not isinstance(value, ast.Call):
        return None
    func = value.func
    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
    return (name, value) if name in ("Constraint", "ConstraintList") else None


def _constraint_expr(call: ast.Call) -> ast.expr | None:
    """The expression of ``Constraint(e)`` or ``Constraint(expr=e)``, else None."""
    if len(call.args) == 1 and not call.keywords:
        return call.args[0]
    if not call.args and len(call.keywords) == 1 and call.keywords[0].arg == "expr":
        return call.keywords[0].value
    return None


def _source(code: str, node: ast.AST) -> str:
    """The node's original text (formatting kept), or regenerated if unavailable."""
    return ast.get_source_segment(code, node) or ast.unparse(node)


def _loop_edits(tree: ast.Module, lines: list[str], code: str) -> list[_Edit]:
    edits: list[_Edit] = []
    for loop in _top_loops(tree):
        created: dict[str, str] = {}  # "obj.attr" -> the ConstraintList() call to create it
        for stmt in _loop_statements(loop):
            if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1):
                continue
            target = stmt.targets[0]
            found = _constraint_call(stmt.value)
            if not (isinstance(target, ast.Attribute) and found and _owns_lines(stmt, lines)):
                continue
            kind, call = found
            name = ast.unparse(target)
            assert stmt.end_lineno is not None
            if kind == "ConstraintList":
                created.setdefault(name, ast.unparse(call))
                edits.append(_Edit(stmt.lineno, stmt.end_lineno, ()))
                continue
            expr = _constraint_expr(call)
            if expr is None:
                continue
            list_call = ast.unparse(call.func)[: -len("Constraint")] + "ConstraintList()"
            created.setdefault(name, list_call)
            ind = _indent(lines[stmt.lineno - 1])
            added = f"{ind}{name}.add({_source(code, expr)})".splitlines()
            edits.append(_Edit(stmt.lineno, stmt.end_lineno, tuple(added)))
        if created:
            ind = _indent(lines[loop.lineno - 1])
            new = tuple(f"{ind}{name} = {call}" for name, call in created.items())
            edits.append(_Edit(loop.lineno, loop.lineno - 1, new))
    return edits


def _solve_edits(tree: ast.Module, lines: list[str], code: str) -> list[_Edit]:
    prefix = _pyomo_prefix(tree)
    if prefix is None:
        return []
    found_check = (
        f"{{r}}.solver.termination_condition in "
        f"({prefix}TerminationCondition.optimal, {prefix}TerminationCondition.feasible)"
    )
    edits: list[_Edit] = []
    for stmt in ast.walk(tree):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target, value = stmt.targets[0], stmt.value
            if not isinstance(target, ast.Name):
                continue
            result = target.id
        elif isinstance(stmt, ast.Expr):
            value = stmt.value
            result = "results" if not re.search(r"\bresults\b", code) else "solve_results"
        else:
            continue
        if not (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and value.func.attr == "solve"
            and value.args
            and not any(k.arg == "load_solutions" for k in value.keywords)
            and _owns_lines(stmt, lines)
        ):
            continue
        call = _source(code, value).rstrip()
        assert call.endswith(")")
        call = call[:-1].rstrip().rstrip(",") + ", load_solutions=False)"
        model = _source(code, value.args[0])
        ind = _indent(lines[stmt.lineno - 1])
        assert stmt.end_lineno is not None
        new = (
            *f"{ind}{result} = {call}".splitlines(),
            f"{ind}if {found_check.format(r=result)}:",
            f"{ind}    {model}.solutions.load_from({result})",
        )
        edits.append(_Edit(stmt.lineno, stmt.end_lineno, new))
    return edits


def repair_loop_constraints(code: str) -> str | None:
    """The program with loop-replaced constraints fixed, or None if nothing changed."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    edits = _loop_edits(tree, code.splitlines(), code)
    return _apply(code, edits) if edits else None


def repair_solve_calls(code: str) -> str | None:
    """The program with Pyomo solve calls made safe on infeasible models, or None."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    edits = _solve_edits(tree, code.splitlines(), code)
    return _apply(code, edits) if edits else None


def repair_program(code: str) -> str | None:
    """Both repairs, one after the other; None if neither changed anything."""
    after_loops = repair_loop_constraints(code)
    after_solve = repair_solve_calls(after_loops or code)
    return after_solve or after_loops


def _offset(line_starts: list[int], lines: list[str], lineno: int, col: int) -> int:
    """Character offset of an AST position (whose column counts UTF-8 bytes)."""
    line = lines[lineno - 1]
    return line_starts[lineno - 1] + len(line.encode()[:col].decode(errors="ignore"))


def repair_duplicate_domain(code: str) -> str | None:
    """Drop ``within=`` from calls that also pass ``domain=``; None if there are none.

    Pyomo treats the two as one argument and refuses both ("Duplicate initialization").
    The call keeps its other arguments, comments and line breaks.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    lines = code.splitlines(keepends=True)
    line_starts = [0]
    for line in lines:
        line_starts.append(line_starts[-1] + len(line))

    def pos(n: ast.expr | ast.keyword, end: bool = False) -> int:
        if end:
            assert n.end_lineno is not None and n.end_col_offset is not None
            return _offset(line_starts, lines, n.end_lineno, n.end_col_offset)
        return _offset(line_starts, lines, n.lineno, n.col_offset)

    cuts: list[tuple[int, int]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        names = [kw.arg for kw in node.keywords]
        if "within" not in names or "domain" not in names:
            continue
        parts: list[ast.expr | ast.keyword] = [*node.args, *node.keywords]
        parts.sort(key=lambda n: (n.lineno, n.col_offset))
        i = next(k for k, n in enumerate(parts) if isinstance(n, ast.keyword) and n.arg == "within")
        if i + 1 < len(parts):  # cut up to the next argument
            cuts.append((pos(parts[i]), pos(parts[i + 1])))
        else:  # last argument: cut from the end of the previous one
            cuts.append((pos(parts[i - 1], end=True), pos(parts[i], end=True)))
    for start, end in sorted(cuts, reverse=True):
        code = code[:start] + code[end:]
    return code if cuts else None

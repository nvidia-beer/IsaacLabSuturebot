"""The interface to the solver: the project imports only names of ``newton_solver_suturebot.__all__``, from its root."""

import ast
from pathlib import Path

import newton_solver_suturebot as solver

ROOT = Path(__file__).parents[1]


def solver_imports(source: str):
    """``(module, name)`` of every import from the solver in ``source``; the name is None for ``import module``."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imports = [(alias.name, None) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and not node.level:
            imports = [(node.module, alias.name) for alias in node.names]
        else:
            continue
        yield from (item for item in imports if item[0].split(".")[0] == solver.__name__)


def test_the_project_imports_only_public_root_names_of_the_solver():
    public = {(solver.__name__, name) for name in (None, *solver.__all__)}
    files = [path for folder in ("src", "scripts", "nsys", "tests") for path in sorted((ROOT / folder).rglob("*.py"))]
    private = {
        f"{path.relative_to(ROOT)}: {module}{f' import {name}' if name else ''}"
        for path in files
        for module, name in solver_imports(path.read_text())
        if (module, name) not in public
    }
    assert files and not private, private

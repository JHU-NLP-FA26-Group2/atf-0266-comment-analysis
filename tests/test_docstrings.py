import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def without_docstring(source):
    """The functions, methods and classes in the source that have no docstring, with their line numbers."""
    return [f"{n.name} (line {n.lineno})" for n in ast.walk(ast.parse(source))
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not ast.get_docstring(n)]


def test_every_function_method_and_class_has_a_docstring():
    """Part 3 asks for a docstring on every function, method and class, in the package, scripts, tests and notebooks."""
    missing = {path.name: without_docstring(path.read_text(encoding="utf-8"))
               for path in [*ROOT.glob("atf_comments/*.py"), *ROOT.glob("scripts/*.py"), *ROOT.glob("tests/*.py")]}
    for path in ROOT.glob("notebooks/*.ipynb"):
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        missing[path.name] = without_docstring("\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code"))
    assert not {name: found for name, found in missing.items() if found}

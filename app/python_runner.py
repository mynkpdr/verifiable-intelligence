from __future__ import annotations

import ast
import subprocess
import sys
from typing import Any

import orjson


class PythonSafetyError(ValueError):
    """Raised when an agent's Python code asks for unsafe capability."""


ALLOWED_IMPORTS = {"collections", "decimal", "math", "statistics"}
FORBIDDEN_NAMES = {
    "__import__",
    "breakpoint",
    "compile",
    "dir",
    "eval",
    "exec",
    "exit",
    "getattr",
    "globals",
    "help",
    "input",
    "locals",
    "open",
    "quit",
    "setattr",
    "vars",
}
FORBIDDEN_ATTRS = {
    "chdir",
    "connect",
    "mkdir",
    "popen",
    "remove",
    "request",
    "rmdir",
    "system",
    "unlink",
    "urlopen",
}


def validate_python_code(code: str) -> None:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise PythonSafetyError(f"Python code could not be parsed: {exc}") from exc

    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if len(functions) != 1 or functions[0].name != "analyze":
        raise PythonSafetyError("Python code must define exactly one function named analyze(rows).")
    if len(functions[0].args.args) != 1 or functions[0].args.args[0].arg != "rows":
        raise PythonSafetyError("analyze must accept exactly one argument named rows.")

    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            _validate_import(node)
            continue
        raise PythonSafetyError("Only imports and def analyze(rows) are allowed at module level.")

    for node in ast.walk(tree):
        if isinstance(node, (ast.AsyncFunctionDef, ast.ClassDef, ast.Global, ast.Nonlocal)):
            raise PythonSafetyError(f"Python node {type(node).__name__} is not allowed.")
        if isinstance(node, ast.Name) and (node.id.startswith("__") or node.id in FORBIDDEN_NAMES):
            raise PythonSafetyError(f"Name '{node.id}' is not allowed.")
        if isinstance(node, ast.Attribute) and (
            node.attr.startswith("__") or node.attr in FORBIDDEN_ATTRS
        ):
            raise PythonSafetyError(f"Attribute '{node.attr}' is not allowed.")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            _validate_import(node)


def run_python_analysis(
    code: str,
    rows: list[dict[str, Any]],
    timeout_seconds: int,
) -> list[dict[str, Any]]:
    validate_python_code(code)
    completed = subprocess.run(
        [sys.executable, "-I", "-S", "-c", _runner_script(code)],
        input=orjson.dumps(rows),
        capture_output=True,
        timeout=timeout_seconds,
        check=False,
    )
    if completed.returncode != 0:
        message = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(message or "Python candidate failed.")
    result = orjson.loads(completed.stdout or b"[]")
    if not isinstance(result, list) or not all(isinstance(row, dict) for row in result):
        raise RuntimeError("Python candidate must return a list of row objects.")
    return result


def _validate_import(node: ast.Import | ast.ImportFrom) -> None:
    if isinstance(node, ast.Import):
        names = [alias.name.split(".")[0] for alias in node.names]
    else:
        names = [(node.module or "").split(".")[0]]
    for name in names:
        if name not in ALLOWED_IMPORTS:
            raise PythonSafetyError(f"Import '{name}' is not allowed.")


def _runner_script(code: str) -> str:
    return f"""
import collections
import decimal
import json
import math
import statistics
import sys

def _limited_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    allowed = {{
        "collections": collections,
        "decimal": decimal,
        "math": math,
        "statistics": statistics,
    }}
    if root not in allowed:
        raise ImportError(f"Import {{name}} is not allowed")
    return allowed[root]

_builtins = {{
    "__import__": _limited_import,
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}}
namespace = {{"__builtins__": _builtins}}
exec({code!r}, namespace)
rows = json.loads(sys.stdin.buffer.read() or b"[]")
result = namespace["analyze"](rows)
if not isinstance(result, list):
    result = [{{"value": result}}]
json.dump(result, sys.stdout, default=str, separators=(",", ":"))
""".strip()

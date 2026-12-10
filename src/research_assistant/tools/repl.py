"""Sandboxed Python REPL tool safe for public web deployment."""

import ast
import io
import math
import queue
import threading
from contextlib import redirect_stdout
from typing import Any, Dict, Set


ALLOWED_IMPORTS: Set[str] = {
    "math",
    "statistics",
    "random",
    "decimal",
    "fractions",
    "itertools",
    "functools",
    "collections",
    "datetime",
    "json",
    "re",
    "string",
    "numpy",
}

BLOCKED_CALLS: Set[str] = {
    "open",
    "eval",
    "exec",
    "compile",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "input",
    "breakpoint",
    "help",
    "dir",
    "memoryview",
}

BLOCKED_ATTRS: Set[str] = {
    "__subclasses__",
    "__globals__",
    "__builtins__",
    "__import__",
    "__class__",
    "__bases__",
    "__mro__",
    "__code__",
    "__dict__",
    "__loader__",
    "__spec__",
    "environ",
    "system",
    "popen",
}

SAFE_BUILTINS: Dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bin": bin,
    "bool": bool,
    "chr": chr,
    "complex": complex,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "format": format,
    "frozenset": frozenset,
    "hex": hex,
    "int": int,
    "isinstance": isinstance,
    "issubclass": issubclass,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "next": next,
    "oct": oct,
    "ord": ord,
    "pow": pow,
    "print": print,
    "range": range,
    "repr": repr,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "type": type,
    "zip": zip,
    "True": True,
    "False": False,
    "None": None,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "ZeroDivisionError": ZeroDivisionError,
    "IndexError": IndexError,
    "KeyError": KeyError,
    "AssertionError": AssertionError,
}


def _safe_import(name: str, globals=None, locals=None, fromlist=(), level=0):
    """Restricted __import__ permitting only allowlisted math/data modules."""
    root = name.split(".", 1)[0]
    if root not in ALLOWED_IMPORTS:
        raise ImportError(
            f"Import of '{name}' is blocked in sandboxed REPL. "
            f"Allowed modules: {sorted(ALLOWED_IMPORTS)}"
        )
    return __import__(name, globals, locals, fromlist, level)


def _validate_ast(code: str) -> None:
    """Reject unsafe imports, calls, and dunder attribute accesses via AST inspection."""
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root not in ALLOWED_IMPORTS:
                    raise PermissionError(
                        f"Blocked import '{alias.name}'. Only safe math/data modules are allowed."
                    )
        elif isinstance(node, ast.ImportFrom):
            module = (node.module or "").split(".", 1)[0]
            if module not in ALLOWED_IMPORTS:
                raise PermissionError(
                    f"Blocked import from '{node.module}'. Only safe math/data modules are allowed."
                )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
                raise PermissionError(f"Blocked builtin call '{node.func.id}' in sandboxed REPL.")
        elif isinstance(node, ast.Attribute):
            if node.attr in BLOCKED_ATTRS or node.attr.startswith("__"):
                raise PermissionError(f"Blocked attribute access '{node.attr}' in sandboxed REPL.")
        elif isinstance(node, ast.Name):
            if node.id in BLOCKED_ATTRS or (node.id.startswith("__") and node.id != "__name__"):
                raise PermissionError(f"Blocked identifier '{node.id}' in sandboxed REPL.")


class SafePythonREPLTool:
    """Sandboxed Python REPL tool safe for public cloud hosting."""

    name: str = "Python_REPL"
    description: str = (
        "A sandboxed Python shell for calculations, algorithms, and data validation. "
        "Supports standard math/data libraries (math, statistics, numpy, json, re, datetime). "
        "Print outputs with print(...)."
    )

    def __init__(self, timeout_seconds: float = 5.0, max_output_chars: int = 4000):
        self.timeout_seconds = timeout_seconds
        self.max_output_chars = max_output_chars

    def invoke(self, code: Any) -> str:
        """Validate and execute Python code inside a restricted sandbox with timeout."""
        code_str = code.get("code", str(code)) if isinstance(code, dict) else str(code)
        code_str = code_str.strip()
        if not code_str:
            return "No Python code provided."

        try:
            _validate_ast(code_str)
        except SyntaxError as e:
            return f"SyntaxError: {e}"
        except PermissionError as e:
            return f"SecurityError: {e}"

        result_queue: "queue.Queue[str]" = queue.Queue(maxsize=1)

        def _worker():
            builtins_env = dict(SAFE_BUILTINS)
            builtins_env["__import__"] = _safe_import
            sandbox_globals: Dict[str, Any] = {
                "__builtins__": builtins_env,
                "__name__": "__main__",
                "math": math,
            }
            stdout_buf = io.StringIO()
            try:
                compiled = compile(code_str, "<sandbox>", "exec")
                with redirect_stdout(stdout_buf):
                    exec(compiled, sandbox_globals, sandbox_globals)
                output = stdout_buf.getvalue()
                if not output.strip():
                    output = "Code executed successfully (no stdout output)."
                if len(output) > self.max_output_chars:
                    output = output[: self.max_output_chars] + "\n... (output truncated)"
                result_queue.put(output)
            except Exception as e:
                result_queue.put(f"{type(e).__name__}: {e}")

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        thread.join(timeout=self.timeout_seconds)

        if thread.is_alive():
            return f"TimeoutError: Code execution exceeded {self.timeout_seconds}s limit."

        try:
            return result_queue.get_nowait()
        except queue.Empty:
            return "Execution finished with no output."

    def run(self, code: str) -> str:
        """Alias for invoke()."""
        return self.invoke(code)


# Alias kept for backward compatibility with existing tests/imports
PythonREPLTool = SafePythonREPLTool


def get_python_repl_tool() -> PythonREPLTool:
    """Get sandboxed Python REPL tool instance."""
    return PythonREPLTool()

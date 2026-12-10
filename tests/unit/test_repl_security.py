"""Security and functionality tests for the sandboxed Python REPL tool."""

import pytest
from research_assistant.tools.repl import SafePythonREPLTool


@pytest.mark.unit
class TestSafePythonREPLSandbox:
    """Verify safe code executes cleanly while dangerous operations are blocked."""

    def test_allows_math_and_multiline_code(self):
        repl = SafePythonREPLTool()
        out = repl.invoke(
            "import math\n"
            "vals = [math.factorial(i) for i in range(1, 6)]\n"
            "print(vals)"
        )
        assert "[1, 2, 6, 24, 120]" in out

    def test_blocks_os_import_and_env_exfiltration(self):
        repl = SafePythonREPLTool()
        out = repl.invoke("import os\nprint(os.environ)")
        assert "SecurityError" in out

    def test_blocks_subprocess_import(self):
        repl = SafePythonREPLTool()
        out = repl.invoke("from subprocess import check_output\nprint(check_output(['whoami']))")
        assert "SecurityError" in out

    def test_blocks_open_file_read(self):
        repl = SafePythonREPLTool()
        out = repl.invoke("print(open('.env').read())")
        assert "SecurityError" in out

    def test_blocks_dunder_subclasses_escape(self):
        repl = SafePythonREPLTool()
        out = repl.invoke("print(().__class__.__bases__[0].__subclasses__())")
        assert "SecurityError" in out

    def test_blocks_dynamic_import_builtin(self):
        repl = SafePythonREPLTool()
        out = repl.invoke("__import__('os').system('echo pwned')")
        assert "SecurityError" in out

    def test_enforces_execution_timeout(self):
        repl = SafePythonREPLTool(timeout_seconds=0.3)
        out = repl.invoke("while True:\n    pass")
        assert "TimeoutError" in out

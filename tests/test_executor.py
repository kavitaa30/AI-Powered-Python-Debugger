"""Unit tests for the Python subprocess execution engine."""

from pathlib import Path

import pytest

from src.core.executor import PythonExecutor, extract_traceback_and_error


def test_successful_execution(tmp_path: Path) -> None:
    script = tmp_path / "ok_script.py"
    script.write_text("print('hello debugger')\n", encoding="utf-8")

    executor = PythonExecutor(timeout=5, allowed_root=tmp_path)
    result = executor.execute_file(script)

    assert result.success is True
    assert result.returncode == 0
    assert result.timed_out is False
    assert "hello debugger" in result.stdout
    assert result.traceback_text == ""


def test_syntax_error_capture(tmp_path: Path) -> None:
    script = tmp_path / "syntax_err.py"
    script.write_text("def broken(:\n    pass\n", encoding="utf-8")

    executor = PythonExecutor(timeout=5, allowed_root=tmp_path)
    result = executor.execute_file(script)

    assert result.success is False
    assert result.returncode != 0
    assert "SyntaxError" in result.stderr
    assert result.error_type == "SyntaxError"


def test_runtime_error_and_traceback_capture(tmp_path: Path) -> None:
    script = tmp_path / "runtime_err.py"
    script.write_text(
        "def boom():\n    items = [1, 2]\n    return items[5]\n\nboom()\n",
        encoding="utf-8",
    )

    executor = PythonExecutor(timeout=5, allowed_root=tmp_path)
    result = executor.execute_file(script)

    assert result.success is False
    assert result.returncode != 0
    assert "Traceback (most recent call last):" in result.traceback_text
    assert result.error_type == "IndexError"
    assert "out of range" in result.error_message


def test_timeout_handling(tmp_path: Path) -> None:
    script = tmp_path / "slow_script.py"
    script.write_text("import time\ntime.sleep(5)\n", encoding="utf-8")

    executor = PythonExecutor(timeout=1, allowed_root=tmp_path)
    result = executor.execute_file(script)

    assert result.success is False
    assert result.timed_out is True
    assert result.error_type == "TimeoutError"
    assert "TimeoutError" in result.traceback_text


def test_refuses_unrelated_file_outside_allowed_root(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("print('outside')\n", encoding="utf-8")

    executor = PythonExecutor(timeout=5, allowed_root=allowed)
    with pytest.raises(PermissionError):
        executor.execute_file(outside)


def test_isolated_execution_strips_api_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeSecretKey1234567890")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-FakeSecretKey123456789012345")

    original = tmp_path / "env_check.py"
    original.write_text("print('placeholder')\n", encoding="utf-8")

    code = (
        "import os\n"
        "print('GEMINI=', os.getenv('GEMINI_API_KEY'))\n"
        "print('OPENAI=', os.getenv('OPENAI_API_KEY'))\n"
    )
    executor = PythonExecutor(timeout=5)
    result = executor.execute_in_isolated_copy(code, original)

    assert result.success is True
    assert "GEMINI= None" in result.stdout
    assert "OPENAI= None" in result.stdout


def test_extract_traceback_and_error_helper() -> None:
    stderr = (
        "Some warning\n"
        "Traceback (most recent call last):\n"
        "  File \"app.py\", line 3, in <module>\n"
        "    print(unknown_var)\n"
        "NameError: name 'unknown_var' is not defined\n"
    )
    tb, etype, emsg = extract_traceback_and_error(stderr)
    assert tb.startswith("Traceback (most recent call last):")
    assert etype == "NameError"
    assert emsg == "name 'unknown_var' is not defined"


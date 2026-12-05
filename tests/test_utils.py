"""Unit tests for diff generation, LLM response parsing, file safety, and redaction."""

import json
from pathlib import Path

import pytest

from src.core.llm import LLMResponseParseError
from src.core.utils import (
    build_fixed_file_path,
    discover_python_files,
    generate_unified_diff,
    parse_llm_debug_response,
    redact_secrets,
    save_code_safely,
    summarize_diff,
)


def test_generate_unified_diff_and_summary() -> None:
    original = "x = 1\ny = 2\nprint(x + z)\n"
    modified = "x = 1\ny = 2\nprint(x + y)\n"

    diff = generate_unified_diff(original, modified, "bug.py", "bug_fixed.py")
    assert "--- bug.py" in diff
    assert "+++ bug_fixed.py" in diff
    assert "-print(x + z)" in diff
    assert "+print(x + y)" in diff

    summary = summarize_diff(diff)
    assert summary["added"] == 1
    assert summary["removed"] == 1
    assert summary["hunks"] == 1


def test_parse_llm_debug_response_json() -> None:
    payload = {
        "root_cause": "Off-by-one loop index.",
        "explanation": "range(len(nums)) accesses nums[i + 1] at the last element.",
        "changes_summary": ["Changed range(len(nums)) to range(len(nums) - 1)"],
        "corrected_code": "nums = [1, 2]\nprint(nums[0])\n",
    }
    suggestion = parse_llm_debug_response(
        json.dumps(payload), provider="gemini", model="gemini-2.5-flash"
    )

    assert suggestion.root_cause == "Off-by-one loop index."
    assert "range(len(nums) - 1)" in suggestion.changes_summary
    assert "print(nums[0])" in suggestion.corrected_code
    assert suggestion.provider == "gemini"


def test_parse_llm_debug_response_fenced_json() -> None:
    raw = (
        "Here is the fix:\n"
        "```json\n"
        "{\n"
        '  "root_cause": "Missing colon",\n'
        '  "explanation": "Added colon to def",\n'
        '  "changes_summary": "Added :",\n'
        '  "corrected_code": "def f():\\n    return 1"\n'
        "}\n"
        "```\n"
    )
    suggestion = parse_llm_debug_response(raw, provider="openai", model="gpt-4o-mini")
    assert suggestion.root_cause == "Missing colon"
    assert "def f():" in suggestion.corrected_code


def test_parse_llm_debug_response_code_block_fallback() -> None:
    raw = (
        "The variable was misspelled.\n\n"
        "```python\n"
        "value = 42\n"
        "print(value)\n"
        "```\n"
    )
    suggestion = parse_llm_debug_response(raw)
    assert "print(value)" in suggestion.corrected_code


def test_parse_llm_debug_response_invalid_raises() -> None:
    with pytest.raises(LLMResponseParseError):
        parse_llm_debug_response("Not valid JSON and no code block here.")

    with pytest.raises(LLMResponseParseError):
        parse_llm_debug_response('{"root_cause": "x", "corrected_code": ""}')


def test_save_code_safely_never_overwrites_original(tmp_path: Path) -> None:
    original = tmp_path / "script.py"
    original.write_text("print(x)\n", encoding="utf-8")

    with pytest.raises(PermissionError):
        save_code_safely(original, "print(1)\n", original_path=original)

    fixed_path = build_fixed_file_path(original, attempt=1)
    assert fixed_path.name == "script_fixed.py"
    saved = save_code_safely(fixed_path, "print(1)\n", original_path=original)
    assert saved.exists()
    assert original.read_text(encoding="utf-8") == "print(x)\n"


def test_redact_secrets() -> None:
    text = (
        "Key1=sk-abcdefghijklmnop123456 "
        "Key2=AIzaSyDummyKey123456789012345 "
        "Custom=my_super_secret_token_99"
    )
    cleaned = redact_secrets(text, ["my_super_secret_token_99"])
    assert "sk-abcdefghijklmnop" not in cleaned
    assert "AIzaSyDummyKey" not in cleaned
    assert "my_super_secret_token_99" not in cleaned
    assert "[REDACTED]" in cleaned


def test_discover_python_files_blocks_traversal(tmp_path: Path) -> None:
    project = tmp_path / "proj"
    project.mkdir()
    (project / "a.py").write_text("print('a')\n", encoding="utf-8")
    outside = tmp_path / "evil.py"
    outside.write_text("print('evil')\n", encoding="utf-8")

    with pytest.raises(ValueError):
        discover_python_files(code_dir=project, files_to_debug=["../evil.py"])


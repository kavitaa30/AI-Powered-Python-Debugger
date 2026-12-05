"""Utility helpers for logging, file discovery, diffs, secret redaction, and parsing."""

from __future__ import annotations

import ast
import difflib
import json
import logging
import re
from pathlib import Path
from typing import Iterable, Optional

from src.core.llm import DebugSuggestion, LLMResponseParseError


SKIP_DIRS = {"__pycache__", ".venv", "venv", "env", ".git", ".pytest_cache", "node_modules"}

_SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"tvly-[A-Za-z0-9\-_]{12,}"),
    re.compile(r"hf_[A-Za-z0-9]{16,}"),
)


def redact_secrets(text: str, secrets: Optional[Iterable[str]] = None) -> str:
    """Mask known secrets and common API key patterns from text."""
    if not text:
        return text
    sanitized = text
    if secrets:
        for secret in secrets:
            if secret and len(secret.strip()) >= 6:
                sanitized = sanitized.replace(secret, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        sanitized = pattern.sub("[REDACTED]", sanitized)
    return sanitized


class SecretRedactingFilter(logging.Filter):
    """Logging filter that strips sensitive API keys from log records."""

    def __init__(self, secrets: Optional[Iterable[str]] = None) -> None:
        super().__init__()
        self.secrets = list(secrets) if secrets else []

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg, self.secrets)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(arg, self.secrets) if isinstance(arg, str) else arg
                    for arg in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: redact_secrets(v, self.secrets) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


def setup_logging(
    verbose: bool = False,
    secrets: Optional[Iterable[str]] = None,
) -> logging.Logger:
    """Configure application logging with secret redaction."""
    logger = logging.getLogger("ai_debugger")
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.handlers.clear()

    handler = logging.StreamHandler()
    handler.setLevel(logging.DEBUG if verbose else logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    handler.setFormatter(formatter)
    handler.addFilter(SecretRedactingFilter(secrets))
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def read_python_file(file_path: Path) -> str:
    """Read UTF-8 source text from a Python file."""
    resolved = file_path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Python file not found: {file_path}")
    if not resolved.is_file():
        raise ValueError(f"Path is not a file: {file_path}")
    if resolved.suffix.lower() != ".py":
        raise ValueError(f"Target must be a .py file, got: {file_path}")
    return resolved.read_text(encoding="utf-8")


def discover_python_files(
    *,
    file_path: Optional[Path] = None,
    code_dir: Optional[Path] = None,
    files_to_debug: Optional[list[str]] = None,
) -> list[Path]:
    """Resolve and validate the exact list of Python files to debug."""
    discovered: list[Path] = []
    seen: set[Path] = set()

    def _add_file(candidate: Path, base_dir: Optional[Path] = None) -> None:
        resolved = candidate.resolve()
        if base_dir is not None:
            resolved_base = base_dir.resolve()
            try:
                resolved.relative_to(resolved_base)
            except ValueError as exc:
                raise ValueError(
                    f"Refusing file outside target directory '{resolved_base}': {candidate}"
                ) from exc
        if not resolved.exists() or not resolved.is_file():
            raise FileNotFoundError(f"Target Python file does not exist: {candidate}")
        if resolved.suffix.lower() != ".py":
            raise ValueError(f"Target file must have a .py extension: {candidate}")
        if resolved not in seen:
            seen.add(resolved)
            discovered.append(resolved)

    if file_path is not None:
        _add_file(file_path)

    if code_dir is not None:
        resolved_dir = code_dir.resolve()
        if not resolved_dir.exists() or not resolved_dir.is_dir():
            raise NotADirectoryError(f"Code directory not found: {code_dir}")

        if files_to_debug:
            for item in files_to_debug:
                candidate = Path(item)
                if not candidate.is_absolute():
                    candidate = resolved_dir / candidate
                _add_file(candidate, base_dir=resolved_dir)
        else:
            for path in sorted(resolved_dir.rglob("*.py")):
                if any(part in SKIP_DIRS for part in path.parts):
                    continue
                if "_fixed" in path.stem:
                    continue
                if path.name == "__init__.py" and path.stat().st_size == 0:
                    continue
                _add_file(path, base_dir=resolved_dir)
    elif files_to_debug:
        for item in files_to_debug:
            _add_file(Path(item))

    return discovered


def generate_unified_diff(
    original_code: str,
    modified_code: str,
    original_label: str = "original.py",
    modified_label: str = "fixed.py",
) -> str:
    """Generate a unified diff string comparing original and modified code."""
    original_lines = original_code.splitlines(keepends=True)
    modified_lines = modified_code.splitlines(keepends=True)

    # Ensure trailing newlines don't produce noisy diff mismatches when consistent
    diff = difflib.unified_diff(
        original_lines,
        modified_lines,
        fromfile=original_label,
        tofile=modified_label,
        lineterm="",
    )
    return "\n".join(line.rstrip("\r\n") for line in diff)


def summarize_diff(diff_text: str) -> dict[str, int]:
    """Return counts of added, removed, and hunk lines from a unified diff."""
    added = 0
    removed = 0
    hunks = 0
    for line in diff_text.splitlines():
        if line.startswith("@@"):
            hunks += 1
        elif line.startswith("+") and not line.startswith("+++"):
            added += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed += 1
    return {"added": added, "removed": removed, "hunks": hunks}


def build_fixed_file_path(
    original_path: Path,
    attempt: Optional[int] = None,
) -> Path:
    """Build a non-overwriting output file path for a suggested fix."""
    parent = original_path.parent
    stem = original_path.stem
    suffix = original_path.suffix or ".py"

    # Strip existing _fixed suffix if re-debugging a fixed copy
    base_stem = re.sub(r"_fixed(?:_attempt_\d+)?$", "", stem)

    if attempt is None or attempt <= 1:
        candidate = parent / f"{base_stem}_fixed{suffix}"
    else:
        candidate = parent / f"{base_stem}_fixed_attempt_{attempt}{suffix}"

    if candidate.resolve() == original_path.resolve():
        candidate = parent / f"{base_stem}_fixed_copy{suffix}"
    return candidate


def save_code_safely(
    target_path: Path,
    code: str,
    original_path: Optional[Path] = None,
    *,
    allow_overwrite_original: bool = False,
) -> Path:
    """Save modified Python code to target_path while protecting the original file."""
    resolved_target = target_path.resolve()
    if (
        original_path is not None
        and not allow_overwrite_original
        and resolved_target == original_path.resolve()
    ):
        raise PermissionError(
            "Refusing to overwrite original source file. Save to a separate file instead."
        )
    resolved_target.parent.mkdir(parents=True, exist_ok=True)
    normalized = code if code.endswith("\n") else code + "\n"
    resolved_target.write_text(normalized, encoding="utf-8")
    return resolved_target


def validate_python_syntax(code: str) -> tuple[bool, Optional[str]]:
    """Check whether code parses as valid Python syntax using ast.parse."""
    try:
        ast.parse(code)
        return True, None
    except SyntaxError as exc:
        return False, f"SyntaxError at line {exc.lineno}: {exc.msg}"


def _strip_code_fences(text: str) -> str:
    """Remove surrounding markdown code fences if present."""
    stripped = text.strip()
    fence_match = re.match(
        r"^```(?:json|python)?\s*\n(.*?)\n```\s*$",
        stripped,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fence_match:
        return fence_match.group(1).strip()
    return stripped


def extract_json_object(raw_text: str) -> Optional[dict]:
    """Extract and decode the first JSON object from an LLM text response."""
    if not raw_text or not raw_text.strip():
        return None

    cleaned = _strip_code_fences(raw_text)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Look for ```json ... ``` blocks inside prose
    for match in re.finditer(
        r"```json\s*\n(.*?)\n```", raw_text, flags=re.DOTALL | re.IGNORECASE
    ):
        try:
            parsed = json.loads(match.group(1).strip())
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    # Balanced-brace scan for embedded JSON objects
    start = raw_text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escape = False
        for idx in range(start, len(raw_text)):
            ch = raw_text[idx]
            if escape:
                escape = False
                continue
            if ch == "\\" and in_string:
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if not in_string:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = raw_text[start : idx + 1]
                        try:
                            parsed = json.loads(candidate)
                            if isinstance(parsed, dict):
                                return parsed
                        except json.JSONDecodeError:
                            break
        start = raw_text.find("{", start + 1)

    return None


def _normalize_changes(value: object) -> str:
    """Normalize changes_summary field whether returned as list or string."""
    if isinstance(value, list):
        items = [str(item).strip() for item in value if str(item).strip()]
        return "\n".join(f"- {item}" for item in items)
    if value is None:
        return ""
    return str(value).strip()


def parse_llm_debug_response(
    raw_text: str,
    *,
    provider: str = "",
    model: str = "",
) -> DebugSuggestion:
    """Parse and validate an LLM debugging response into a DebugSuggestion."""
    if not raw_text or not raw_text.strip():
        raise LLMResponseParseError("LLM returned an empty response.")

    data = extract_json_object(raw_text)
    if data is not None:
        corrected_code = data.get("corrected_code") or data.get("fixed_code") or ""
        if isinstance(corrected_code, str):
            corrected_code = _strip_code_fences(corrected_code)
        else:
            corrected_code = ""

        root_cause = str(data.get("root_cause") or "").strip()
        explanation = str(data.get("explanation") or "").strip()
        changes_summary = _normalize_changes(
            data.get("changes_summary") or data.get("changes")
        )

        if not corrected_code.strip():
            raise LLMResponseParseError(
                "LLM JSON response is missing non-empty 'corrected_code'."
            )

        return DebugSuggestion(
            root_cause=root_cause or "See explanation.",
            explanation=explanation or root_cause or "No detailed explanation provided.",
            corrected_code=corrected_code,
            changes_summary=changes_summary or "Applied AI-suggested fix.",
            raw_response=raw_text,
            provider=provider,
            model=model,
        )

    # Fallback: attempt to extract a ```python code block from structured text
    code_match = re.search(
        r"```python\s*\n(.*?)\n```", raw_text, flags=re.DOTALL | re.IGNORECASE
    )
    if not code_match:
        raise LLMResponseParseError(
            "Could not parse JSON or a Python code block from the LLM response."
        )

    corrected_code = code_match.group(1).strip()
    if not corrected_code:
        raise LLMResponseParseError("Extracted Python code block is empty.")

    prose = raw_text[: code_match.start()].strip()
    return DebugSuggestion(
        root_cause="Parsed from unstructured LLM response.",
        explanation=prose or "No explanation provided outside the code block.",
        corrected_code=corrected_code,
        changes_summary="Extracted corrected Python code block.",
        raw_response=raw_text,
        provider=provider,
        model=model,
    )


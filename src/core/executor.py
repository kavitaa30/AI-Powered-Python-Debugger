"""Controlled Python subprocess execution engine with timeout and isolation helpers."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Optional

from configs.default_config import DEFAULT_TIMEOUT_SECONDS
from src.core.utils import redact_secrets

logger = logging.getLogger("ai_debugger.executor")

SANDBOX_SECURITY_WARNING = (
    "SECURITY NOTICE: Python code is executed in a local subprocess, NOT a full "
    "security sandbox. Only debug and run code you trust."
)

_SENSITIVE_ENV_KEYS = {
    "GEMINI_API_KEY",
    "OPENAI_API_KEY",
    "TAVILY_API_KEY",
    "SERPER_API_KEY",
    "HF_TOKEN",
    "HUGGINGFACE_API_TOKEN",
    "HUGGINGFACEHUB_API_TOKEN",
}

_EXCEPTION_LINE_RE = re.compile(
    r"^(?P<etype>[A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Warning|Interrupt|Exit)):\s*(?P<emsg>.*)$"
)


@dataclass
class ExecutionResult:
    """Outcome of running a Python script in a subprocess."""

    file_path: str
    returncode: int
    stdout: str
    stderr: str
    traceback_text: str
    timed_out: bool
    duration_seconds: float
    error_type: str = ""
    error_message: str = ""

    @property
    def success(self) -> bool:
        """Return True if the script exited cleanly without timing out."""
        return self.returncode == 0 and not self.timed_out


def extract_traceback_and_error(stderr: str) -> tuple[str, str, str]:
    """Extract traceback block, exception type, and exception message from stderr."""
    if not stderr or not stderr.strip():
        return "", "", ""

    tb_index = stderr.find("Traceback (most recent call last):")
    traceback_text = stderr[tb_index:].strip() if tb_index != -1 else stderr.strip()

    error_type = ""
    error_message = ""
    for line in reversed(traceback_text.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        match = _EXCEPTION_LINE_RE.match(stripped)
        if match:
            error_type = match.group("etype")
            error_message = match.group("emsg").strip()
            break

    if not error_type and traceback_text:
        # Handle bare exception names like "KeyboardInterrupt" or "SystemExit"
        last_line = traceback_text.splitlines()[-1].strip()
        if ":" in last_line:
            parts = last_line.split(":", 1)
            error_type = parts[0].strip()
            error_message = parts[1].strip()
        else:
            error_type = last_line

    return traceback_text, error_type, error_message


class PythonExecutor:
    """Executes Python scripts in controlled subprocesses with timeouts."""

    def __init__(
        self,
        timeout: int = DEFAULT_TIMEOUT_SECONDS,
        allowed_root: Optional[Path] = None,
        secret_values: Optional[list[str]] = None,
    ) -> None:
        if timeout <= 0:
            raise ValueError("Execution timeout must be a positive integer.")
        self.timeout = timeout
        self.allowed_root = allowed_root.resolve() if allowed_root else None
        self.secret_values = secret_values or []

    def _validate_target(self, file_path: Path) -> Path:
        """Ensure target exists, is a .py file, and is within allowed_root if set."""
        resolved = file_path.resolve()
        if not resolved.exists() or not resolved.is_file():
            raise FileNotFoundError(f"Python file does not exist: {file_path}")
        if resolved.suffix.lower() != ".py":
            raise ValueError(f"Refusing to execute non-Python file: {file_path}")
        if self.allowed_root is not None:
            try:
                resolved.relative_to(self.allowed_root)
            except ValueError as exc:
                raise PermissionError(
                    f"Refusing to execute file outside allowed scope '{self.allowed_root}': {resolved}"
                ) from exc
        return resolved

    def _build_sanitized_env(self, extra_pythonpath: Optional[Path] = None) -> dict[str, str]:
        """Copy process environment while stripping API keys and adding optional PYTHONPATH."""
        env = {
            key: value
            for key, value in os.environ.items()
            if key.upper() not in _SENSITIVE_ENV_KEYS
        }
        env["PYTHONIOENCODING"] = "utf-8"
        if extra_pythonpath is not None:
            existing = env.get("PYTHONPATH", "")
            parts = [str(extra_pythonpath)]
            if existing:
                parts.append(existing)
            env["PYTHONPATH"] = os.pathsep.join(parts)
        return env

    def execute_file(
        self,
        file_path: Path,
        *,
        working_dir: Optional[Path] = None,
        timeout: Optional[int] = None,
        extra_pythonpath: Optional[Path] = None,
        skip_scope_check: bool = False,
    ) -> ExecutionResult:
        """Run a Python file in a subprocess and capture stdout, stderr, and traceback."""
        resolved = (
            file_path.resolve() if skip_scope_check else self._validate_target(file_path)
        )
        effective_timeout = timeout if timeout is not None else self.timeout
        cwd = working_dir.resolve() if working_dir else resolved.parent
        env = self._build_sanitized_env(extra_pythonpath=extra_pythonpath)

        logger.debug("Executing %s (timeout=%ss, cwd=%s)", resolved, effective_timeout, cwd)
        start = time.monotonic()
        try:
            completed = subprocess.run(
                [sys.executable, str(resolved)],
                cwd=str(cwd),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=effective_timeout,
            )
            duration = time.monotonic() - start
            stdout = redact_secrets(completed.stdout or "", self.secret_values)
            stderr = redact_secrets(completed.stderr or "", self.secret_values)
            tb_text, error_type, error_msg = (
                ("", "", "")
                if completed.returncode == 0
                else extract_traceback_and_error(stderr)
            )
            return ExecutionResult(
                file_path=str(resolved),
                returncode=completed.returncode,
                stdout=stdout,
                stderr=stderr,
                traceback_text=tb_text,
                timed_out=False,
                duration_seconds=round(duration, 4),
                error_type=error_type,
                error_message=error_msg,
            )
        except subprocess.TimeoutExpired as exc:
            duration = time.monotonic() - start
            stdout = redact_secrets(
                exc.stdout.decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or ""),
                self.secret_values,
            )
            stderr = redact_secrets(
                exc.stderr.decode("utf-8", errors="replace")
                if isinstance(exc.stderr, bytes)
                else (exc.stderr or ""),
                self.secret_values,
            )
            timeout_msg = f"TimeoutError: Execution exceeded {effective_timeout} seconds."
            combined_tb = f"{stderr.strip()}\n{timeout_msg}".strip()
            return ExecutionResult(
                file_path=str(resolved),
                returncode=-1,
                stdout=stdout,
                stderr=stderr,
                traceback_text=combined_tb,
                timed_out=True,
                duration_seconds=round(duration, 4),
                error_type="TimeoutError",
                error_message=f"Execution exceeded {effective_timeout} seconds.",
            )

    def execute_in_isolated_copy(
        self,
        code: str,
        original_path: Path,
        *,
        timeout: Optional[int] = None,
    ) -> ExecutionResult:
        """Write candidate code to a temporary directory and execute it in isolation."""
        resolved_original = original_path.resolve()
        with tempfile.TemporaryDirectory(prefix="ai_debug_isolated_") as tmp_dir:
            tmp_path = Path(tmp_dir) / resolved_original.name
            normalized = code if code.endswith("\n") else code + "\n"
            tmp_path.write_text(normalized, encoding="utf-8")

            # Allow sibling imports from original parent while keeping tmp_dir first on sys.path
            return self.execute_file(
                tmp_path,
                working_dir=Path(tmp_dir),
                timeout=timeout,
                extra_pythonpath=resolved_original.parent,
                skip_scope_check=True,
            )


"""Core AI-powered Python debugging workflow orchestrator and report generator."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Callable, Optional

from configs.default_config import AppConfig
from src.core.executor import ExecutionResult, PythonExecutor, SANDBOX_SECURITY_WARNING
from src.core.llm import AttemptContext, BaseLLM, DebugRequest, DebugSuggestion, LLMError
from src.core.utils import (
    build_fixed_file_path,
    generate_unified_diff,
    read_python_file,
    redact_secrets,
    save_code_safely,
    summarize_diff,
    validate_python_syntax,
)
from src.internet.search import InternetSearcher

logger = logging.getLogger("ai_debugger.debugger")

ConfirmCallback = Callable[[str], bool]
OutputCallback = Callable[[str], None]


@dataclass
class AttemptRecord:
    """Detailed record of a single AI debugging iteration."""

    attempt_number: int
    root_cause: str
    explanation: str
    changes_summary: str
    diff_text: str
    diff_summary: dict[str, int]
    saved_file: Optional[str] = None
    executed: bool = False
    execution_success: Optional[bool] = None
    error_after_fix: str = ""
    stdout_after_fix: str = ""


@dataclass
class DebuggingReport:
    """Complete summary of a debugging session for a single Python file."""

    original_file: str
    llm_provider: str
    llm_model: str
    initial_error: str
    root_cause_explanation: str
    suggested_changes: str
    attempts_count: int
    final_status: str
    diff_summary: dict[str, int]
    final_diff: str
    final_fixed_file: Optional[str] = None
    final_stdout: str = ""
    attempts: list[AttemptRecord] = field(default_factory=list)
    report_markdown_path: Optional[str] = None
    report_json_path: Optional[str] = None
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


def _default_output(message: str) -> None:
    """Default console output printer."""
    print(message)


def _default_confirm(prompt: str) -> bool:
    """Interactive yes/no confirmation prompt defaulting to No for safety."""
    try:
        answer = input(f"{prompt} [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer in {"y", "yes"}


class AIDebugger:
    """Coordinates execution, AI analysis, safe diff review, verification, and reporting."""

    def __init__(
        self,
        config: AppConfig,
        llm: Optional[BaseLLM],
        executor: Optional[PythonExecutor] = None,
        searcher: Optional[InternetSearcher] = None,
        *,
        confirm_save_callback: Optional[ConfirmCallback] = None,
        confirm_execute_callback: Optional[ConfirmCallback] = None,
        output_callback: Optional[OutputCallback] = None,
    ) -> None:
        self.config = config
        self.llm = llm
        self.executor = executor or PythonExecutor(
            timeout=config.execution_timeout,
            secret_values=config.get_secret_values(),
        )
        self.searcher = searcher or InternetSearcher(
            provider=config.search_provider,
            tavily_api_key=config.tavily_api_key,
            serper_api_key=config.serper_api_key,
        )
        self.confirm_save = confirm_save_callback or _default_confirm
        self.confirm_execute = confirm_execute_callback or _default_confirm
        self.emit = output_callback or _default_output

    def _emit_section(self, title: str, body: str) -> None:
        self.emit(f"\n--- {title} ---")
        if body:
            self.emit(body)

    def _gather_internet_context(self, result: ExecutionResult) -> str:
        """Optionally query internet search for error context without crashing on failures."""
        if not self.config.enable_internet_search:
            return ""
        self.emit(
            f"[Internet Search] Looking up troubleshooting context via '{self.searcher.provider}'..."
        )
        results, warning = self.searcher.search_error(
            error_type=result.error_type,
            error_message=result.error_message,
            traceback_text=result.traceback_text,
        )
        if warning:
            self.emit(f"[Internet Search Notice] {warning}")
        if not results:
            return ""
        for item in results:
            self.emit(f"  - {item.title} ({item.url})")
        return self.searcher.format_context_for_prompt(results)

    def _write_reports(self, report: DebuggingReport, original_path: Path) -> None:
        """Persist sanitized Markdown and JSON debugging reports into reports/."""
        reports_dir = self.config.reports_dir
        reports_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        base_name = f"{original_path.stem}_report_{timestamp}"
        md_path = reports_dir / f"{base_name}.md"
        json_path = reports_dir / f"{base_name}.json"

        secrets = self.config.get_secret_values()
        diff_summary_str = (
            f"+{report.diff_summary.get('added', 0)} / "
            f"-{report.diff_summary.get('removed', 0)} lines "
            f"({report.diff_summary.get('hunks', 0)} hunks)"
        )

        md_lines = [
            f"# Debugging Report: `{original_path.name}`",
            "",
            f"- **Original File:** `{report.original_file}`",
            f"- **LLM Provider:** `{report.llm_provider}` (`{report.llm_model}`)",
            f"- **Final Status:** `{report.final_status}`",
            f"- **Attempts:** `{report.attempts_count}`",
            f"- **Fixed File:** `{report.final_fixed_file or 'Not saved'}`",
            f"- **Code Difference Summary:** {diff_summary_str}",
            f"- **Generated At (UTC):** `{report.created_at}`",
            "",
            "## Initial Error",
            "```text",
            report.initial_error or "(No error)",
            "```",
            "",
            "## Root Cause Explanation",
            report.root_cause_explanation or "(N/A)",
            "",
            "## Suggested Changes",
            report.suggested_changes or "(None)",
            "",
            "## Code Difference (Original vs Final)",
            "```diff",
            report.final_diff or "(No changes)",
            "```",
        ]
        if report.final_stdout.strip():
            md_lines.extend(
                [
                    "",
                    "## Final Execution Output (stdout)",
                    "```text",
                    report.final_stdout.strip(),
                    "```",
                ]
            )

        md_content = redact_secrets("\n".join(md_lines) + "\n", secrets)
        md_path.write_text(md_content, encoding="utf-8")

        report.report_markdown_path = str(md_path)
        report.report_json_path = str(json_path)
        json_payload = redact_secrets(
            json.dumps(asdict(report), indent=2),
            secrets,
        )
        json_path.write_text(json_payload + "\n", encoding="utf-8")

    def debug_file(self, target_file: Path) -> DebuggingReport:
        """Run the complete debugging workflow for a single Python file."""
        resolved_path = target_file.resolve()
        original_code = read_python_file(resolved_path)

        self.emit(f"\n============================================================")
        self.emit(f"Debugging file: {resolved_path}")
        self.emit(SANDBOX_SECURITY_WARNING)
        self.emit(f"============================================================")

        initial_exec = self.executor.execute_file(resolved_path)
        if initial_exec.success:
            self._emit_section(
                "Initial Execution Succeeded",
                initial_exec.stdout.strip() or "(Program exited with code 0 and no output)",
            )
            report = DebuggingReport(
                original_file=str(resolved_path),
                llm_provider=self.llm.provider_name if self.llm else self.config.llm_provider,
                llm_model=self.llm.model_name if self.llm else "N/A",
                initial_error="",
                root_cause_explanation="No error detected; initial execution succeeded.",
                suggested_changes="None required.",
                attempts_count=0,
                final_status="passed_initially",
                diff_summary={"added": 0, "removed": 0, "hunks": 0},
                final_diff="",
                final_stdout=initial_exec.stdout,
            )
            self._write_reports(report, resolved_path)
            self.emit(f"\nReport saved to: {report.report_markdown_path}")
            return report

        initial_error = initial_exec.traceback_text or initial_exec.stderr or "Execution failed."
        self._emit_section("Initial Execution Failed", initial_error)

        if self.llm is None:
            raise LLMError(
                "An error was detected, but no LLM provider is initialized to analyze it."
            )

        current_code = original_code
        current_exec = initial_exec
        previous_attempts: list[AttemptContext] = []
        attempt_records: list[AttemptRecord] = []
        last_suggestion: Optional[DebugSuggestion] = None
        last_diff = ""
        last_saved_path: Optional[Path] = None
        final_status = "unresolved_max_attempts"
        final_stdout = ""

        for attempt in range(1, self.config.max_attempts + 1):
            self.emit(
                f"\n[Attempt {attempt}/{self.config.max_attempts}] "
                f"Requesting analysis from {self.llm.provider_name} ({self.llm.model_name})..."
            )
            internet_context = self._gather_internet_context(current_exec)
            request = DebugRequest(
                file_path=str(resolved_path),
                code=current_code,
                traceback=current_exec.traceback_text or current_exec.stderr,
                stdout=current_exec.stdout,
                stderr=current_exec.stderr,
                attempt=attempt,
                max_attempts=self.config.max_attempts,
                previous_attempts=list(previous_attempts),
                internet_context=internet_context,
            )

            suggestion = self.llm.analyze_and_fix(request)
            last_suggestion = suggestion

            syntax_ok, syntax_err = validate_python_syntax(suggestion.corrected_code)
            if not syntax_ok:
                self.emit(f"[Warning] Suggested code has a syntax issue: {syntax_err}")

            candidate_save_path = build_fixed_file_path(resolved_path, attempt=attempt)
            diff_vs_current = generate_unified_diff(
                current_code,
                suggestion.corrected_code,
                original_label=resolved_path.name,
                modified_label=candidate_save_path.name,
            )
            diff_vs_original = generate_unified_diff(
                original_code,
                suggestion.corrected_code,
                original_label=resolved_path.name,
                modified_label=candidate_save_path.name,
            )
            last_diff = diff_vs_original or diff_vs_current
            diff_stats = summarize_diff(last_diff)

            self._emit_section("Root Cause", suggestion.root_cause)
            self._emit_section("Explanation", suggestion.explanation)
            self._emit_section("Suggested Changes", suggestion.changes_summary)
            self._emit_section(
                "Unified Diff (Review Before Applying)",
                diff_vs_current or "(No textual differences produced)",
            )

            record = AttemptRecord(
                attempt_number=attempt,
                root_cause=suggestion.root_cause,
                explanation=suggestion.explanation,
                changes_summary=suggestion.changes_summary,
                diff_text=diff_vs_current,
                diff_summary=diff_stats,
            )

            if self.config.auto_save:
                saved_path = save_code_safely(
                    candidate_save_path,
                    suggestion.corrected_code,
                    original_path=resolved_path,
                    allow_overwrite_original=not self.config.save_original,
                )
                last_saved_path = saved_path
                record.saved_file = str(saved_path)
                self.emit(f"[Auto-Save] Saved reviewed fix to separate file: {saved_path}")
            else:
                if not self.confirm_save(
                    f"Apply and save suggested fix to separate file '{candidate_save_path}'?"
                ):
                    self.emit("User declined saving the proposed fix.")
                    attempt_records.append(record)
                    final_status = "declined_by_user"
                    break
                saved_path = save_code_safely(
                    candidate_save_path,
                    suggestion.corrected_code,
                    original_path=resolved_path,
                    allow_overwrite_original=not self.config.save_original,
                )
                last_saved_path = saved_path
                record.saved_file = str(saved_path)
                self.emit(f"Saved fixed file to: {saved_path}")

            # Safety requirement: NEVER execute AI-generated code automatically without user confirmation.
            if not self.confirm_execute(
                f"Execute '{candidate_save_path.name}' in an isolated subprocess to verify the fix?"
            ):
                self.emit(
                    "Skipped executing AI-generated code (user confirmation required). "
                    f"Saved file remains at: {last_saved_path}"
                )
                attempt_records.append(record)
                final_status = "saved_pending_verification"
                break

            verify_exec = self.executor.execute_in_isolated_copy(
                suggestion.corrected_code,
                resolved_path,
            )
            record.executed = True
            record.execution_success = verify_exec.success
            record.stdout_after_fix = verify_exec.stdout

            if verify_exec.success:
                self._emit_section(
                    f"Verification Succeeded on Attempt {attempt}",
                    verify_exec.stdout.strip() or "(Exited cleanly with code 0)",
                )
                attempt_records.append(record)
                final_status = "resolved"
                final_stdout = verify_exec.stdout
                break

            error_after = (
                verify_exec.traceback_text or verify_exec.stderr or "Execution failed."
            )
            record.error_after_fix = error_after
            attempt_records.append(record)
            self._emit_section(f"Attempt {attempt} Still Failed", error_after)

            previous_attempts.append(
                AttemptContext(
                    attempt_number=attempt,
                    error_summary=f"{verify_exec.error_type}: {verify_exec.error_message}".strip(": "),
                    changes_tried=suggestion.changes_summary,
                )
            )
            current_code = suggestion.corrected_code
            current_exec = verify_exec

        final_diff_summary = summarize_diff(last_diff)
        report = DebuggingReport(
            original_file=str(resolved_path),
            llm_provider=self.llm.provider_name,
            llm_model=self.llm.model_name,
            initial_error=initial_error,
            root_cause_explanation=(
                last_suggestion.explanation if last_suggestion else "No explanation generated."
            ),
            suggested_changes=(
                last_suggestion.changes_summary if last_suggestion else "None"
            ),
            attempts_count=len(attempt_records),
            final_status=final_status,
            diff_summary=final_diff_summary,
            final_diff=last_diff,
            final_fixed_file=str(last_saved_path) if last_saved_path else None,
            final_stdout=final_stdout,
            attempts=attempt_records,
        )
        self._write_reports(report, resolved_path)
        self.emit(f"\nDebugging report saved to: {report.report_markdown_path}")
        return report


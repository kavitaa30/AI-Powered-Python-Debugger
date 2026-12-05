"""CLI entry point, argument parsing, and session orchestration."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Optional, Sequence

from configs.default_config import (
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_TIMEOUT_SECONDS,
    SUPPORTED_LLM_PROVIDERS,
    SUPPORTED_SEARCH_PROVIDERS,
    load_config,
)
from src.core.debugger import AIDebugger
from src.core.executor import PythonExecutor
from src.core.llm import LLMError, MissingAPIKeyError, ModelDownloadApprovalError
from src.core.llm_factory import LLMFactory
from src.core.utils import discover_python_files, setup_logging


def build_parser() -> argparse.ArgumentParser:
    """Create and configure the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="ai-py-debug",
        description=(
            "AI-Powered Python Debugging Tool: run Python files, diagnose tracebacks "
            "with LLMs, review diffs safely, and verify fixes."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py --file examples/buggy_example.py\n"
            "  python main.py --file examples/buggy_example.py --llm_type gemini\n"
            "  python main.py --file examples/buggy_example.py --llm_type openai --max_attempts 3\n"
            "  python main.py --code_dir examples/sample_project --files_to_debug app.py\n"
            "  python main.py --file examples/buggy_example.py --enable_internet_search\n"
        ),
    )

    target_group = parser.add_argument_group("Target selection")
    target_group.add_argument(
        "--file",
        type=Path,
        help="Path to a single Python file to debug.",
    )
    target_group.add_argument(
        "--code_dir",
        type=Path,
        help="Path to a Python project directory to debug.",
    )
    target_group.add_argument(
        "--files_to_debug",
        nargs="+",
        help="Specific Python file(s) (relative to --code_dir or standalone paths).",
    )

    llm_group = parser.add_argument_group("LLM and debugging options")
    llm_group.add_argument(
        "--llm_type",
        choices=SUPPORTED_LLM_PROVIDERS,
        default=None,
        help="LLM provider to use (default: LLM_PROVIDER env var or 'gemini').",
    )
    llm_group.add_argument(
        "--max_attempts",
        type=int,
        default=DEFAULT_MAX_ATTEMPTS,
        help=f"Maximum AI debugging retry attempts (default: {DEFAULT_MAX_ATTEMPTS}).",
    )
    llm_group.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"Subprocess execution timeout in seconds (default: {DEFAULT_TIMEOUT_SECONDS}).",
    )
    llm_group.add_argument(
        "--enable_internet_search",
        action="store_true",
        help="Enable optional internet search for error troubleshooting context.",
    )
    llm_group.add_argument(
        "--search_provider",
        choices=SUPPORTED_SEARCH_PROVIDERS,
        default=None,
        help="Search provider when --enable_internet_search is set (default: stackexchange).",
    )
    llm_group.add_argument(
        "--auto_save",
        action="store_true",
        help=(
            "Automatically save reviewed fixes to a separate *_fixed.py file without "
            "prompting for file save (never bypasses execution confirmation or overwrites originals)."
        ),
    )
    llm_group.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging.",
    )
    return parser


def _prompt_hf_download(model_name: str) -> bool:
    """Prompt the user before downloading a large Hugging Face model."""
    print(
        f"\n[Hugging Face] Model '{model_name}' is not in your local cache.\n"
        "Downloading may require several GB of disk space and bandwidth."
    )
    try:
        answer = input("Approve downloading this model from Hugging Face? [y/N]: ")
    except (EOFError, KeyboardInterrupt):
        return False
    return answer.strip().lower() in {"y", "yes"}


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Validate parsed CLI arguments and exit with helpful usage if invalid."""
    if not args.file and not args.code_dir and not args.files_to_debug:
        parser.error(
            "You must specify at least one target using --file, --code_dir, or --files_to_debug."
        )
    if args.max_attempts <= 0:
        parser.error("--max_attempts must be a positive integer (>= 1).")
    if args.timeout <= 0:
        parser.error("--timeout must be a positive integer (>= 1).")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the AI-Powered Python Debugging Tool CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(parser, args)

    config = load_config(
        llm_provider=args.llm_type,
        max_attempts=args.max_attempts,
        execution_timeout=args.timeout,
        enable_internet_search=args.enable_internet_search,
        search_provider=args.search_provider,
        auto_save=args.auto_save,
        verbose=args.verbose,
    )
    setup_logging(verbose=config.verbose, secrets=config.get_secret_values())

    try:
        target_files = discover_python_files(
            file_path=args.file,
            code_dir=args.code_dir,
            files_to_debug=args.files_to_debug,
        )
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if not target_files:
        print("No Python files found matching your target selection.", file=sys.stderr)
        return 2

    allowed_root = args.code_dir.resolve() if args.code_dir else None
    executor = PythonExecutor(
        timeout=config.execution_timeout,
        allowed_root=allowed_root,
        secret_values=config.get_secret_values(),
    )

    try:
        llm = LLMFactory.create(
            config.llm_provider,
            config,
            download_approval_callback=_prompt_hf_download,
        )
    except (MissingAPIKeyError, ModelDownloadApprovalError, LLMError) as exc:
        print(f"LLM Configuration Error: {exc}", file=sys.stderr)
        return 1

    debugger = AIDebugger(config=config, llm=llm, executor=executor)

    overall_exit_code = 0
    for target in target_files:
        try:
            report = debugger.debug_file(target)
            if report.final_status not in {"passed_initially", "resolved"}:
                overall_exit_code = 1
        except (MissingAPIKeyError, ModelDownloadApprovalError, LLMError) as exc:
            print(f"LLM Error while debugging '{target}': {exc}", file=sys.stderr)
            overall_exit_code = 1
        except (FileNotFoundError, PermissionError, ValueError) as exc:
            print(f"File/Execution Error for '{target}': {exc}", file=sys.stderr)
            overall_exit_code = 1

    return overall_exit_code


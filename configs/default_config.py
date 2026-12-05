"""Default configuration and environment loading utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Optional

try:
    from dotenv import dotenv_values, load_dotenv
    HAS_PYTHON_DOTENV = True
except ImportError:  # pragma: no cover - fallback when dotenv is not yet installed
    HAS_PYTHON_DOTENV = False

    def dotenv_values(*_args: object, **_kwargs: object) -> dict[str, Optional[str]]:
        return {}

    def load_dotenv(*_args: object, **_kwargs: object) -> bool:
        return False


PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE: Path = PROJECT_ROOT / ".env"

DEFAULT_MAX_ATTEMPTS: int = 3
DEFAULT_TIMEOUT_SECONDS: int = 15
DEFAULT_LLM_PROVIDER: str = "gemini"
DEFAULT_ENABLE_INTERNET_SEARCH: bool = False
DEFAULT_SAVE_ORIGINAL: bool = True

DEFAULT_GEMINI_MODEL: str = "gemini-3.5-flash-lite"
DEFAULT_OPENAI_MODEL: str = "gpt-4o-mini"
DEFAULT_HUGGINGFACE_MODEL: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
DEFAULT_SEARCH_PROVIDER: str = "stackexchange"
DEFAULT_REPORTS_DIR: str = "reports"

SUPPORTED_LLM_PROVIDERS: tuple[str, ...] = ("gemini", "openai", "huggingface")
SUPPORTED_SEARCH_PROVIDERS: tuple[str, ...] = ("stackexchange", "tavily", "serper")


def _parse_bool(value: Optional[str], default: bool = False) -> bool:
    """Parse a string environment flag into a boolean."""
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class AppConfig:
    """Runtime configuration for the AI debugging application."""

    llm_provider: str = DEFAULT_LLM_PROVIDER
    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    execution_timeout: int = DEFAULT_TIMEOUT_SECONDS
    enable_internet_search: bool = DEFAULT_ENABLE_INTERNET_SEARCH
    save_original: bool = DEFAULT_SAVE_ORIGINAL
    auto_save: bool = False
    verbose: bool = False

    gemini_api_key: Optional[str] = field(default=None, repr=False)
    openai_api_key: Optional[str] = field(default=None, repr=False)
    gemini_model: str = DEFAULT_GEMINI_MODEL
    openai_model: str = DEFAULT_OPENAI_MODEL
    huggingface_model: str = DEFAULT_HUGGINGFACE_MODEL
    hf_allow_model_download: bool = False

    search_provider: str = DEFAULT_SEARCH_PROVIDER
    tavily_api_key: Optional[str] = field(default=None, repr=False)
    serper_api_key: Optional[str] = field(default=None, repr=False)

    reports_dir: Path = Path(DEFAULT_REPORTS_DIR)

    def get_secret_values(self) -> list[str]:
        """Return non-empty secret strings so loggers/reporters can redact them."""
        secrets = [
            self.gemini_api_key,
            self.openai_api_key,
            self.tavily_api_key,
            self.serper_api_key,
        ]
        return [s for s in secrets if s and len(s.strip()) >= 6]


def load_config(
    env_file: Optional[Path] = None,
    *,
    llm_provider: Optional[str] = None,
    max_attempts: Optional[int] = None,
    execution_timeout: Optional[int] = None,
    enable_internet_search: Optional[bool] = None,
    search_provider: Optional[str] = None,
    auto_save: Optional[bool] = None,
    verbose: Optional[bool] = None,
    reports_dir: Optional[Path] = None,
) -> AppConfig:
    """Load configuration from project root .env / environment and apply CLI overrides."""
    resolved_env_file = env_file.resolve() if env_file is not None else DEFAULT_ENV_FILE
    if resolved_env_file.exists():
        load_dotenv(dotenv_path=resolved_env_file, override=False)
        # Fill any environment keys that exist as empty strings in the shell
        for key, value in dotenv_values(dotenv_path=resolved_env_file).items():
            if value and not (os.getenv(key) or "").strip():
                os.environ[key] = value

    resolved_provider = (
        llm_provider or os.getenv("LLM_PROVIDER") or DEFAULT_LLM_PROVIDER
    ).strip().lower()

    resolved_search_provider = (
        search_provider or os.getenv("SEARCH_PROVIDER") or DEFAULT_SEARCH_PROVIDER
    ).strip().lower()

    return AppConfig(
        llm_provider=resolved_provider,
        max_attempts=max_attempts if max_attempts is not None else DEFAULT_MAX_ATTEMPTS,
        execution_timeout=(
            execution_timeout if execution_timeout is not None else DEFAULT_TIMEOUT_SECONDS
        ),
        enable_internet_search=(
            enable_internet_search
            if enable_internet_search is not None
            else DEFAULT_ENABLE_INTERNET_SEARCH
        ),
        save_original=DEFAULT_SAVE_ORIGINAL,
        auto_save=bool(auto_save) if auto_save is not None else False,
        verbose=bool(verbose) if verbose is not None else False,
        gemini_api_key=(os.getenv("GEMINI_API_KEY") or "").strip() or None,
        openai_api_key=(os.getenv("OPENAI_API_KEY") or "").strip() or None,
        gemini_model=(os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip(),
        openai_model=(os.getenv("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL).strip(),
        huggingface_model=(
            os.getenv("HUGGINGFACE_MODEL") or DEFAULT_HUGGINGFACE_MODEL
        ).strip(),
        hf_allow_model_download=_parse_bool(
            os.getenv("HF_ALLOW_MODEL_DOWNLOAD"), default=False
        ),
        search_provider=resolved_search_provider,
        tavily_api_key=(os.getenv("TAVILY_API_KEY") or "").strip() or None,
        serper_api_key=(os.getenv("SERPER_API_KEY") or "").strip() or None,
        reports_dir=reports_dir if reports_dir is not None else Path(DEFAULT_REPORTS_DIR),
    )


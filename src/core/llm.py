"""Abstract LLM provider interfaces, data models, and exceptions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


class LLMError(Exception):
    """Base exception raised by LLM provider integrations."""


class MissingAPIKeyError(LLMError):
    """Raised when a required provider API key is missing or empty."""

    def __init__(self, provider: str, env_var: str, instructions: str) -> None:
        self.provider = provider
        self.env_var = env_var
        self.instructions = instructions
        super().__init__(
            f"Missing API key for '{provider}' ({env_var}). {instructions}"
        )


class LLMResponseParseError(LLMError):
    """Raised when an LLM response cannot be parsed into a valid DebugSuggestion."""


class ModelDownloadApprovalError(LLMError):
    """Raised when a local model is not cached and download was not approved."""


@dataclass
class AttemptContext:
    """Summary of a prior failed debugging attempt passed to subsequent prompts."""

    attempt_number: int
    error_summary: str
    changes_tried: str


@dataclass
class DebugRequest:
    """Input payload sent to an LLM provider for error analysis and fixing."""

    file_path: str
    code: str
    traceback: str
    stdout: str = ""
    stderr: str = ""
    attempt: int = 1
    max_attempts: int = 3
    previous_attempts: list[AttemptContext] = field(default_factory=list)
    internet_context: str = ""


@dataclass
class DebugSuggestion:
    """Structured debugging analysis and suggested code fix returned by an LLM."""

    root_cause: str
    explanation: str
    corrected_code: str
    changes_summary: str
    raw_response: str = ""
    provider: str = ""
    model: str = ""


class BaseLLM(ABC):
    """Abstract base class for all LLM debugging providers."""

    provider_name: str = "base"

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    @abstractmethod
    def analyze_and_fix(self, request: DebugRequest) -> DebugSuggestion:
        """Analyze Python code and traceback, returning a structured DebugSuggestion."""
        raise NotImplementedError


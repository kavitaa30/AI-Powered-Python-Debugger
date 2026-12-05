"""OpenAI LLM provider implementation using the official OpenAI Python SDK."""

from __future__ import annotations

import logging
import os
from typing import Optional

from configs.default_config import DEFAULT_OPENAI_MODEL
from src.core.llm import BaseLLM, DebugRequest, DebugSuggestion, LLMError, MissingAPIKeyError
from src.core.utils import parse_llm_debug_response, redact_secrets
from src.prompts.debugging_prompt import SYSTEM_PROMPT, build_debugging_prompt

logger = logging.getLogger("ai_debugger.llms.openai")


class OpenAILLM(BaseLLM):
    """Debugging LLM backed by the official OpenAI Python SDK."""

    provider_name = "openai"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        *,
        client: Optional[object] = None,
    ) -> None:
        resolved_model = (
            model_name or os.getenv("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL
        ).strip()
        super().__init__(model_name=resolved_model)
        self._api_key = (api_key or os.getenv("OPENAI_API_KEY") or "").strip()

        if client is not None:
            self._client = client
            return

        if not self._api_key:
            raise MissingAPIKeyError(
                provider="openai",
                env_var="OPENAI_API_KEY",
                instructions=(
                    "Set OPENAI_API_KEY in your .env file or PowerShell session "
                    "($env:OPENAI_API_KEY='your-key') and re-run."
                ),
            )

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise LLMError(
                "The 'openai' package is not installed. Run: pip install openai"
            ) from exc

        self._client = OpenAI(api_key=self._api_key)

    def analyze_and_fix(self, request: DebugRequest) -> DebugSuggestion:
        """Send code and traceback to OpenAI Chat Completions and parse the fix."""
        user_prompt = build_debugging_prompt(request)
        logger.debug("Sending debug request to OpenAI model '%s'", self.model_name)

        try:
            response = self._client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                response_format={"type": "json_object"},
            )
            raw_text = response.choices[0].message.content or ""
        except Exception as exc:
            safe_msg = redact_secrets(str(exc), [self._api_key] if self._api_key else None)
            raise LLMError(f"OpenAI API request failed: {safe_msg}") from exc

        return parse_llm_debug_response(
            raw_text,
            provider=self.provider_name,
            model=self.model_name,
        )


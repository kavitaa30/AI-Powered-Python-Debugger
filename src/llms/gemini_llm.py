"""Google Gemini LLM provider implementation using the official Google Gen AI SDK."""

from __future__ import annotations

import logging
import os
from typing import Optional

from configs.default_config import DEFAULT_GEMINI_MODEL
from src.core.llm import BaseLLM, DebugRequest, DebugSuggestion, LLMError, MissingAPIKeyError
from src.core.utils import parse_llm_debug_response, redact_secrets
from src.prompts.debugging_prompt import SYSTEM_PROMPT, build_debugging_prompt

logger = logging.getLogger("ai_debugger.llms.gemini")


class GeminiLLM(BaseLLM):
    """Debugging LLM backed by the official Google Gen AI Python SDK (google-genai)."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        *,
        client: Optional[object] = None,
    ) -> None:
        resolved_model = (
            model_name or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        ).strip()
        super().__init__(model_name=resolved_model)
        self._api_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()

        if client is not None:
            self._client = client
            return

        if not self._api_key:
            raise MissingAPIKeyError(
                provider="gemini",
                env_var="GEMINI_API_KEY",
                instructions=(
                    "Set GEMINI_API_KEY in your .env file or PowerShell session "
                    "($env:GEMINI_API_KEY='your-key') from Google AI Studio and re-run."
                ),
            )

        try:
            from google import genai
        except ImportError as exc:
            raise LLMError(
                "The 'google-genai' package is not installed. Run: pip install google-genai"
            ) from exc

        self._client = genai.Client(api_key=self._api_key)

    def analyze_and_fix(self, request: DebugRequest) -> DebugSuggestion:
        """Send code and traceback to Google Gemini and parse the structured suggestion."""
        user_prompt = build_debugging_prompt(request)
        logger.debug("Sending debug request to Gemini model '%s'", self.model_name)

        try:
            from google.genai import types

            config = types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.1,
                response_mime_type="application/json",
            )
            response = self._client.models.generate_content(
                model=self.model_name,
                contents=user_prompt,
                config=config,
            )
            raw_text = getattr(response, "text", None) or ""
        except ImportError:
            # Fallback if a mock client is injected without google.genai installed
            try:
                response = self._client.models.generate_content(
                    model=self.model_name,
                    contents=f"{SYSTEM_PROMPT}\n\n{user_prompt}",
                )
                raw_text = getattr(response, "text", None) or ""
            except Exception as exc:
                safe_msg = redact_secrets(
                    str(exc), [self._api_key] if self._api_key else None
                )
                raise LLMError(f"Gemini API request failed: {safe_msg}") from exc
        except Exception as exc:
            safe_msg = redact_secrets(str(exc), [self._api_key] if self._api_key else None)
            raise LLMError(f"Gemini API request failed: {safe_msg}") from exc

        return parse_llm_debug_response(
            raw_text,
            provider=self.provider_name,
            model=self.model_name,
        )


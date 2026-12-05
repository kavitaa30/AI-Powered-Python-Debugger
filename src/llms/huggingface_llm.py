"""Optional local Hugging Face Transformers LLM provider with explicit download consent.

System Requirements & Limitations:
- Requires optional packages: `transformers` and `torch` (not installed by default).
- Local code models (1.5B-7B+ parameters) require substantial disk space (3-15+ GB),
  RAM (8-16+ GB), and ideally a CUDA GPU for acceptable inference latency.
- Smaller models may produce less reliable JSON formatting or weaker multi-step fixes
  than hosted frontier models (Gemini / OpenAI).
- Large models are NEVER downloaded automatically without explicit user approval
  (via interactive confirmation or HF_ALLOW_MODEL_DOWNLOAD=true).
"""

from __future__ import annotations

import logging
import os
from typing import Callable, Optional

from configs.default_config import DEFAULT_HUGGINGFACE_MODEL
from src.core.llm import (
    BaseLLM,
    DebugRequest,
    DebugSuggestion,
    LLMError,
    ModelDownloadApprovalError,
)
from src.core.utils import parse_llm_debug_response
from src.prompts.debugging_prompt import SYSTEM_PROMPT, build_debugging_prompt

logger = logging.getLogger("ai_debugger.llms.huggingface")


class HuggingFaceLLM(BaseLLM):
    """Optional local LLM provider powered by Hugging Face Transformers."""

    provider_name = "huggingface"

    def __init__(
        self,
        model_name: Optional[str] = None,
        *,
        allow_download: bool = False,
        download_approval_callback: Optional[Callable[[str], bool]] = None,
        pipeline_fn: Optional[object] = None,
    ) -> None:
        resolved_model = (
            model_name or os.getenv("HUGGINGFACE_MODEL") or DEFAULT_HUGGINGFACE_MODEL
        ).strip()
        super().__init__(model_name=resolved_model)
        self.allow_download = allow_download or (
            os.getenv("HF_ALLOW_MODEL_DOWNLOAD", "").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        self.download_approval_callback = download_approval_callback
        self._pipeline = pipeline_fn

    def _ensure_pipeline(self) -> object:
        """Lazily load local Hugging Face pipeline while preventing unapproved downloads."""
        if self._pipeline is not None:
            return self._pipeline

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
        except ImportError as exc:
            raise LLMError(
                "Hugging Face support requires optional dependencies 'transformers' and 'torch'. "
                "Install them with: pip install transformers torch"
            ) from exc

        is_cached = True
        try:
            AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
            AutoModelForCausalLM.from_pretrained(self.model_name, local_files_only=True)
        except Exception:
            is_cached = False

        if not is_cached and not self.allow_download:
            approved = False
            if self.download_approval_callback is not None:
                approved = bool(self.download_approval_callback(self.model_name))
            if not approved:
                raise ModelDownloadApprovalError(
                    f"Hugging Face model '{self.model_name}' is not present in your local cache. "
                    "Automatic downloads of large models are disabled by default. "
                    "Approve the prompt when asked, set HF_ALLOW_MODEL_DOWNLOAD=true, "
                    "or use '--llm_type gemini' / '--llm_type openai'."
                )

        logger.info("Loading Hugging Face model '%s'...", self.model_name)
        try:
            self._pipeline = pipeline(
                "text-generation",
                model=self.model_name,
                device_map="auto",
            )
        except Exception as exc:
            raise LLMError(
                f"Failed to initialize Hugging Face pipeline for '{self.model_name}': {exc}"
            ) from exc
        return self._pipeline

    def analyze_and_fix(self, request: DebugRequest) -> DebugSuggestion:
        """Generate debugging analysis and fix using a local Hugging Face pipeline."""
        pipe = self._ensure_pipeline()
        prompt = f"{SYSTEM_PROMPT}\n\n{build_debugging_prompt(request)}\n\nJSON Response:\n"
        logger.debug("Running local inference with Hugging Face model '%s'", self.model_name)

        try:
            outputs = pipe(
                prompt,
                max_new_tokens=1024,
                do_sample=False,
                return_full_text=False,
            )
            if isinstance(outputs, list) and outputs:
                raw_text = str(outputs[0].get("generated_text", ""))
            else:
                raw_text = str(outputs)
        except Exception as exc:
            raise LLMError(f"Hugging Face inference failed: {exc}") from exc

        return parse_llm_debug_response(
            raw_text,
            provider=self.provider_name,
            model=self.model_name,
        )


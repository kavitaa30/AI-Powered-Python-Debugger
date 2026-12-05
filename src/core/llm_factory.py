"""Factory for instantiating configured LLM providers cleanly."""

from __future__ import annotations

from typing import Callable, Optional

from configs.default_config import AppConfig
from src.core.llm import BaseLLM, LLMError
from src.llms.gemini_llm import GeminiLLM
from src.llms.huggingface_llm import HuggingFaceLLM
from src.llms.openai_llm import OpenAILLM

ProviderBuilder = Callable[[AppConfig, Optional[Callable[[str], bool]]], BaseLLM]


class LLMFactory:
    """Registry-backed factory for creating LLM provider instances."""

    _registry: dict[str, ProviderBuilder] = {}

    @classmethod
    def register_provider(cls, name: str, builder: ProviderBuilder) -> None:
        """Register a custom or built-in LLM provider builder under a lowercase name."""
        key = name.strip().lower()
        if not key:
            raise ValueError("Provider name cannot be empty.")
        cls._registry[key] = builder

    @classmethod
    def available_providers(cls) -> list[str]:
        """Return sorted list of registered LLM provider names."""
        return sorted(cls._registry.keys())

    @classmethod
    def create(
        cls,
        provider_name: Optional[str],
        config: AppConfig,
        *,
        download_approval_callback: Optional[Callable[[str], bool]] = None,
    ) -> BaseLLM:
        """Instantiate an LLM provider matching provider_name or config.llm_provider."""
        resolved_name = (provider_name or config.llm_provider or "").strip().lower()
        builder = cls._registry.get(resolved_name)
        if builder is None:
            supported = ", ".join(cls.available_providers())
            raise LLMError(
                f"Unsupported LLM provider '{resolved_name}'. Available providers: {supported}"
            )
        return builder(config, download_approval_callback)


def _build_gemini(
    config: AppConfig, _approval_cb: Optional[Callable[[str], bool]]
) -> BaseLLM:
    return GeminiLLM(
        api_key=config.gemini_api_key,
        model_name=config.gemini_model,
    )


def _build_openai(
    config: AppConfig, _approval_cb: Optional[Callable[[str], bool]]
) -> BaseLLM:
    return OpenAILLM(
        api_key=config.openai_api_key,
        model_name=config.openai_model,
    )


def _build_huggingface(
    config: AppConfig, approval_cb: Optional[Callable[[str], bool]]
) -> BaseLLM:
    return HuggingFaceLLM(
        model_name=config.huggingface_model,
        allow_download=config.hf_allow_model_download,
        download_approval_callback=approval_cb,
    )


LLMFactory.register_provider("gemini", _build_gemini)
LLMFactory.register_provider("openai", _build_openai)
LLMFactory.register_provider("huggingface", _build_huggingface)


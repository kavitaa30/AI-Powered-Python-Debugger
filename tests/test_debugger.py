"""Unit and integration tests for LLM providers, debugger workflow, retries, and reports."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

from configs.default_config import AppConfig, load_config
from src.cli.main import main as cli_main
from src.core.debugger import AIDebugger
from src.core.llm import (
    BaseLLM,
    DebugRequest,
    DebugSuggestion,
    MissingAPIKeyError,
    ModelDownloadApprovalError,
)
from src.core.llm_factory import LLMFactory
from src.internet.search import InternetSearcher
from src.llms.gemini_llm import GeminiLLM
from src.llms.huggingface_llm import HuggingFaceLLM
from src.llms.openai_llm import OpenAILLM


class FakeLLM(BaseLLM):
    """Deterministic mock LLM returning queued responses for testing."""

    provider_name = "fake"

    def __init__(self, suggestions: list[DebugSuggestion]) -> None:
        super().__init__(model_name="fake-model-v1")
        self._suggestions = list(suggestions)
        self.calls: list[DebugRequest] = []

    def analyze_and_fix(self, request: DebugRequest) -> DebugSuggestion:
        self.calls.append(request)
        if not self._suggestions:
            raise AssertionError("FakeLLM ran out of queued suggestions")
        return self._suggestions.pop(0)


def test_missing_api_keys_raise_clear_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    cfg_gemini = AppConfig(llm_provider="gemini", gemini_api_key=None)
    with pytest.raises(MissingAPIKeyError) as g_exc:
        LLMFactory.create("gemini", cfg_gemini)
    assert "GEMINI_API_KEY" in str(g_exc.value)

    cfg_openai = AppConfig(llm_provider="openai", openai_api_key=None)
    with pytest.raises(MissingAPIKeyError) as o_exc:
        LLMFactory.create("openai", cfg_openai)
    assert "OPENAI_API_KEY" in str(o_exc.value)


def test_cli_handles_missing_api_key_gracefully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import configs.default_config as default_config

    monkeypatch.setattr(default_config, "DEFAULT_ENV_FILE", tmp_path / ".env")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    buggy = tmp_path / "bug.py"
    buggy.write_text("print(undefined_name)\n", encoding="utf-8")

    exit_code = cli_main(["--file", str(buggy), "--llm_type", "gemini"])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "GEMINI_API_KEY" in captured.err


def test_load_config_reads_project_root_env_regardless_of_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import configs.default_config as default_config

    fake_env = tmp_path / ".env"
    fake_env.write_text("GEMINI_API_KEY=AIzaDummyRootEnvTest123456\n", encoding="utf-8")
    other_cwd = tmp_path / "subdir"
    other_cwd.mkdir()

    monkeypatch.chdir(other_cwd)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(default_config, "DEFAULT_ENV_FILE", fake_env)

    cfg = load_config()
    assert cfg.gemini_api_key == "AIzaDummyRootEnvTest123456"


def test_openai_provider_with_mocked_sdk() -> None:
    payload = json.dumps(
        {
            "root_cause": "Undefined variable",
            "explanation": "Defined greeting before print.",
            "changes_summary": ["Defined greeting = 'hi'"],
            "corrected_code": "greeting = 'hi'\nprint(greeting)\n",
        }
    )
    fake_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=payload))]
    )
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **_kwargs: fake_response)
        )
    )

    llm = OpenAILLM(api_key="sk-test-1234567890", model_name="gpt-4o-mini", client=fake_client)
    suggestion = llm.analyze_and_fix(
        DebugRequest(file_path="app.py", code="print(greeting)", traceback="NameError")
    )
    assert suggestion.provider == "openai"
    assert "greeting = 'hi'" in suggestion.corrected_code


def test_gemini_provider_with_mocked_sdk() -> None:
    payload = json.dumps(
        {
            "root_cause": "Zero division",
            "explanation": "Guarded divisor against zero.",
            "changes_summary": ["Used divisor = 2"],
            "corrected_code": "print(10 / 2)\n",
        }
    )
    fake_client = SimpleNamespace(
        models=SimpleNamespace(generate_content=lambda **_kwargs: SimpleNamespace(text=payload))
    )

    llm = GeminiLLM(
        api_key="AIzaTestKey1234567890",
        model_name="gemini-2.5-flash",
        client=fake_client,
    )
    suggestion = llm.analyze_and_fix(
        DebugRequest(file_path="div.py", code="print(10 / 0)", traceback="ZeroDivisionError")
    )
    assert suggestion.provider == "gemini"
    assert "10 / 2" in suggestion.corrected_code


def test_huggingface_requires_download_approval_when_not_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_ALLOW_MODEL_DOWNLOAD", raising=False)

    class _FailCache:
        @staticmethod
        def from_pretrained(*_args: object, **_kwargs: object) -> object:
            raise OSError("Not in local cache")

    import sys

    fake_transformers = SimpleNamespace(
        AutoTokenizer=_FailCache,
        AutoModelForCausalLM=_FailCache,
        pipeline=lambda *_a, **_kw: None,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    llm = HuggingFaceLLM(
        model_name="Qwen/Qwen2.5-Coder-1.5B-Instruct",
        allow_download=False,
        download_approval_callback=lambda _m: False,
    )
    with pytest.raises(ModelDownloadApprovalError):
        llm.analyze_and_fix(
            DebugRequest(file_path="a.py", code="print(x)", traceback="NameError")
        )


def test_debugger_resolves_after_retry_and_generates_report(tmp_path: Path) -> None:
    buggy = tmp_path / "calc.py"
    buggy.write_text("nums = [1, 2]\nprint(nums[5])\n", encoding="utf-8")

    reports_dir = tmp_path / "reports"
    config = load_config(
        llm_provider="gemini",
        max_attempts=3,
        execution_timeout=5,
        reports_dir=reports_dir,
    )
    config.gemini_api_key = "AIzaFakeSecretShouldNeverLeakInReport12345"

    bad_suggestion = DebugSuggestion(
        root_cause="Wrong index",
        explanation="Still out of bounds on attempt 1.",
        corrected_code="nums = [1, 2]\nprint(nums[3])\n",
        changes_summary="Changed index 5 to 3",
        provider="fake",
        model="fake-model-v1",
    )
    good_suggestion = DebugSuggestion(
        root_cause="Index out of range",
        explanation="Used valid index 1.",
        corrected_code="nums = [1, 2]\nprint(nums[1])\n",
        changes_summary="Changed index to 1",
        provider="fake",
        model="fake-model-v1",
    )

    fake_llm = FakeLLM([bad_suggestion, good_suggestion])
    debugger = AIDebugger(
        config=config,
        llm=fake_llm,
        confirm_save_callback=lambda _msg: True,
        confirm_execute_callback=lambda _msg: True,
        output_callback=lambda _msg: None,
    )

    report = debugger.debug_file(buggy)

    assert report.final_status == "resolved"
    assert report.attempts_count == 2
    assert "2" in report.final_stdout
    # Original file remains untouched
    assert "nums[5]" in buggy.read_text(encoding="utf-8")
    assert report.final_fixed_file is not None
    assert Path(report.final_fixed_file).exists()
    assert report.report_markdown_path is not None
    assert report.report_json_path is not None

    md_text = Path(report.report_markdown_path).read_text(encoding="utf-8")
    json_text = Path(report.report_json_path).read_text(encoding="utf-8")
    assert "AIzaFakeSecretShouldNeverLeakInReport12345" not in md_text
    assert "AIzaFakeSecretShouldNeverLeakInReport12345" not in json_text
    assert "IndexError" in md_text


def test_debugger_respects_retry_limit(tmp_path: Path) -> None:
    buggy = tmp_path / "still_broken.py"
    buggy.write_text("print(missing_a)\n", encoding="utf-8")

    config = AppConfig(
        llm_provider="gemini",
        max_attempts=2,
        execution_timeout=5,
        reports_dir=tmp_path / "reports",
    )
    suggestions = [
        DebugSuggestion(
            root_cause="Bad var",
            explanation="Tried missing_b",
            corrected_code="print(missing_b)\n",
            changes_summary="Renamed to missing_b",
            provider="fake",
            model="fake-model-v1",
        ),
        DebugSuggestion(
            root_cause="Bad var",
            explanation="Tried missing_c",
            corrected_code="print(missing_c)\n",
            changes_summary="Renamed to missing_c",
            provider="fake",
            model="fake-model-v1",
        ),
    ]

    fake_llm = FakeLLM(suggestions)
    debugger = AIDebugger(
        config=config,
        llm=fake_llm,
        confirm_save_callback=lambda _msg: True,
        confirm_execute_callback=lambda _msg: True,
        output_callback=lambda _msg: None,
    )

    report = debugger.debug_file(buggy)
    assert report.final_status == "unresolved_max_attempts"
    assert report.attempts_count == 2
    assert len(fake_llm.calls) == 2


def test_auto_save_never_bypasses_execution_confirmation(tmp_path: Path) -> None:
    buggy = tmp_path / "unsafe.py"
    buggy.write_text("print(unknown_var)\n", encoding="utf-8")

    config = AppConfig(
        llm_provider="gemini",
        max_attempts=2,
        execution_timeout=5,
        auto_save=True,
        reports_dir=tmp_path / "reports",
    )
    fake_llm = FakeLLM(
        [
            DebugSuggestion(
                root_cause="Undefined variable",
                explanation="Defined variable.",
                corrected_code="unknown_var = 'ok'\nprint(unknown_var)\n",
                changes_summary="Defined unknown_var",
                provider="fake",
                model="fake-model-v1",
            )
        ]
    )

    execute_prompted = False

    def deny_execute(_msg: str) -> bool:
        nonlocal execute_prompted
        execute_prompted = True
        return False

    debugger = AIDebugger(
        config=config,
        llm=fake_llm,
        confirm_execute_callback=deny_execute,
        output_callback=lambda _msg: None,
    )

    report = debugger.debug_file(buggy)
    assert execute_prompted is True
    assert report.final_status == "saved_pending_verification"
    assert report.final_fixed_file is not None
    assert Path(report.final_fixed_file).exists()


def test_internet_search_handles_network_failure_gracefully(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_network_error(*_args: object, **_kwargs: object) -> object:
        raise requests.ConnectionError("Simulated offline environment")

    monkeypatch.setattr(requests, "get", raise_network_error)
    searcher = InternetSearcher(provider="stackexchange")
    results, warning = searcher.search_error(
        error_type="IndexError",
        error_message="list index out of range",
        traceback_text="IndexError: list index out of range",
    )
    assert results == []
    assert warning is not None
    assert "Network error" in warning


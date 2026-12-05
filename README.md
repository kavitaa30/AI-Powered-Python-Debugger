# AI-Powered Python Debugging Tool

An AI-powered command-line debugging assistant that executes Python files or project directories in controlled subprocesses, captures tracebacks and exit codes, diagnoses root causes with Large Language Models (**Google Gemini**, **OpenAI**, or optional local **Hugging Face** models), displays unified diffs for safe human review, and iteratively verifies fixes within a configurable retry limit.

---

## Key Features

- **Controlled Subprocess Execution:** Captures `stdout`, `stderr`, exit codes, and tracebacks with configurable timeouts (`--timeout`) and directory-scope guards.
- **Modular Multi-LLM Support:** Switch providers cleanly via `LLMFactory` and `--llm_type`:
  - **Google Gemini** (`google-genai` SDK) — default provider
  - **OpenAI** (`openai` SDK)
  - **Hugging Face Transformers** (optional local inference with explicit download approval)
- **Human-in-the-Loop Safety:**
  - Never overwrites original source files by default (saves fixes to separate `*_fixed.py` files).
  - Never executes AI-generated code automatically without user confirmation (even with `--auto_save`).
  - Displays root cause explanations and unified diffs (`difflib`) before saving or verifying.
  - Verifies approved fixes in an isolated temporary directory while stripping API keys from child environments.
- **Iterative Retry Loop:** Passes failed attempts and updated tracebacks back to the LLM up to `--max_attempts` (default: `3`).
- **Optional Internet-Assisted Debugging:** Disabled by default; `--enable_internet_search` queries Stack Exchange (`api.stackexchange.com`), Tavily, or Serper and isolates retrieved snippets as untrusted reference context.
- **Automated Debugging Reports:** Generates secret-redacted Markdown and JSON reports in `reports/`.

---

## Architecture

1. **CLI Layer (`src/cli/main.py`, `main.py`):** Parses and validates CLI options, loads `.env` configuration, sets up secret-redacting logging, and discovers target `.py` files.
2. **Core Orchestrator (`src/core/debugger.py`):** Coordinates initial execution, optional search lookup, LLM analysis, diff review, confirmation prompts, isolated verification, retries, and report generation.
3. **Execution Engine (`src/core/executor.py`):** Runs target scripts and temporary isolated copies in subprocesses with timeout enforcement and sanitized environment variables.
4. **LLM Abstraction & Factory (`src/core/llm.py`, `src/core/llm_factory.py`, `src/llms/`):** Decouples core debugging workflows from provider SDKs (`GeminiLLM`, `OpenAILLM`, `HuggingFaceLLM`).
5. **Prompts & Utilities (`src/prompts/debugging_prompt.py`, `src/core/utils.py`):** Builds structured JSON debugging prompts, validates responses, computes unified diffs, and redacts secrets.
6. **Internet Search (`src/internet/search.py`):** Strips local paths from error queries and handles network errors gracefully.

---

## Technology Stack

- **Language:** Python 3.11+ (tested on Python 3.14)
- **LLM SDKs:** `google-genai`, `openai`, optional `transformers` + `torch`
- **Configuration & CLI:** `argparse`, `python-dotenv`, `logging`
- **Execution & Diffing:** Python standard library (`subprocess`, `tempfile`, `difflib`, `ast`)
- **HTTP & Testing:** `requests`, `pytest`

---

## Project Structure

```text
ai-powered-python-debugging-tool/
├── configs/
│   ├── __init__.py
│   └── default_config.py
├── examples/
│   ├── buggy_example.py
│   └── sample_project/
│       ├── __init__.py
│       ├── calculator.py
│       └── app.py
├── reports/
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── cli/
│   │   ├── __init__.py
│   │   └── main.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── debugger.py
│   │   ├── executor.py
│   │   ├── llm.py
│   │   ├── llm_factory.py
│   │   └── utils.py
│   ├── internet/
│   │   ├── __init__.py
│   │   └── search.py
│   ├── llms/
│   │   ├── __init__.py
│   │   ├── gemini_llm.py
│   │   ├── huggingface_llm.py
│   │   └── openai_llm.py
│   └── prompts/
│       ├── __init__.py
│       └── debugging_prompt.py
├── tests/
│   ├── __init__.py
│   ├── test_debugger.py
│   ├── test_executor.py
│   └── test_utils.py
├── .env.example
├── .gitignore
├── LICENSE
├── main.py
├── README.md
└── requirements.txt
```

---

## Installation & Setup

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd ai-powered-python-debugging-tool
```

### 2. Create and Activate a Virtual Environment

**Windows Command Prompt (`cmd.exe`):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**Windows PowerShell:**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.)*

**macOS / Linux (`bash` / `zsh`):**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(Optional)* Install local Hugging Face dependencies only if you plan to run local models:
```bash
pip install transformers torch
```

---

## Environment Variables & API Configuration

Create your local `.env` file from the template (`.env` is gitignored; never commit secrets):

- **Windows CMD:** `copy .env.example .env`
- **Windows PowerShell:** `Copy-Item .env.example .env`
- **macOS / Linux:** `cp .env.example .env`

### Environment Variables Reference

| Variable | Description | Default / Example |
|---|---|---|
| `GEMINI_API_KEY` | Google AI Studio API key (required for `gemini`) | *(empty)* |
| `OPENAI_API_KEY` | OpenAI API key (required for `openai`) | *(empty)* |
| `GEMINI_MODEL` | Gemini model ID | `gemini-3.5-flash-lite` |
| `OPENAI_MODEL` | OpenAI model ID | `gpt-4o-mini` |
| `LLM_PROVIDER` | Default LLM provider (`gemini`, `openai`, `huggingface`) | `gemini` |
| `HUGGINGFACE_MODEL` | Hugging Face repo ID for local inference | `Qwen/Qwen2.5-Coder-1.5B-Instruct` |
| `HF_ALLOW_MODEL_DOWNLOAD` | Allow uncached Hugging Face model downloads without prompting | `false` |
| `SEARCH_PROVIDER` | Search backend (`stackexchange`, `tavily`, `serper`) | `stackexchange` |
| `TAVILY_API_KEY` | Tavily API key (required when `SEARCH_PROVIDER=tavily`) | *(empty)* |
| `SERPER_API_KEY` | Serper API key (required when `SEARCH_PROVIDER=serper`) | *(empty)* |

### Getting a Gemini API Key
1. Open [Google AI Studio](https://aistudio.google.com/) and create an API key.
2. Add `GEMINI_API_KEY=<your-key>` to your local `.env` file, or export it for the current shell session:
   - **CMD:** `set GEMINI_API_KEY=your_key_here`
   - **PowerShell:** `$env:GEMINI_API_KEY="your_key_here"`
   - **macOS / Linux:** `export GEMINI_API_KEY="your_key_here"`

---

## Supported LLM Providers

1. **Google Gemini (`--llm_type gemini`):** Uses the official `google-genai` SDK. Recommended default for fast structured debugging.
2. **OpenAI (`--llm_type openai`):** Uses the official `openai` SDK with JSON response formatting.
3. **Hugging Face (`--llm_type huggingface`):** Optional local inference using `transformers` and `torch`. Requires 3–15+ GB disk space, 8–16+ GB RAM, and ideally a CUDA GPU. Large models are never downloaded automatically unless cached locally or explicitly approved (`HF_ALLOW_MODEL_DOWNLOAD=true` or interactive prompt).

---

## Usage & CLI Options

| Flag | Description | Default |
|---|---|---|
| `--file` | Path to a single Python file to debug | `None` |
| `--code_dir` | Path to a Python project directory to debug | `None` |
| `--files_to_debug` | Specific Python file(s) (relative to `--code_dir` or standalone) | `None` |
| `--llm_type` | Provider override (`gemini`, `openai`, `huggingface`) | `gemini` |
| `--max_attempts` | Maximum AI debugging retry attempts | `3` |
| `--timeout` | Subprocess execution timeout in seconds | `15` |
| `--enable_internet_search` | Enable external error lookup for extra context | `False` |
| `--search_provider` | Search backend (`stackexchange`, `tavily`, `serper`) | `stackexchange` |
| `--auto_save` | Auto-save reviewed fixes to `*_fixed.py` without save prompt (still asks before executing AI code) | `False` |
| `--verbose` | Enable debug logging | `False` |

### Usage Examples

```bash
# Debug the included example using the default Gemini provider
python main.py --file examples/buggy_example.py

# Explicitly choose Gemini or OpenAI
python main.py --file examples/buggy_example.py --llm_type gemini
python main.py --file examples/buggy_example.py --llm_type openai --max_attempts 3

# Enable internet-assisted troubleshooting context
python main.py --file examples/buggy_example.py --enable_internet_search

# Debug a specific file inside a project directory
python main.py --code_dir examples/sample_project --files_to_debug app.py

# Debug all Python files in a directory with verbose logging
python main.py --code_dir examples/sample_project --verbose
```

### Sample Debugging Output

```text
============================================================
Debugging file: .../examples/buggy_example.py
SECURITY NOTICE: Python code is executed in a local subprocess, NOT a full security sandbox. Only debug and run code you trust.
============================================================

--- Initial Execution Failed ---
Traceback (most recent call last):
  File ".../examples/buggy_example.py", line 20, in <module>
    main()
  File ".../examples/buggy_example.py", line 15, in main
    result = calculate_moving_differences(sample)
  File ".../examples/buggy_example.py", line 9, in calculate_moving_differences
    differences.append(numbers[i + 1] - numbers[i])
IndexError: list index out of range

[Attempt 1/3] Requesting analysis from gemini (gemini-3.5-flash-lite)...

--- Root Cause ---
The loop iterates up to `len(numbers)`, causing `numbers[i + 1]` to raise an IndexError on the final iteration.

--- Unified Diff (Review Before Applying) ---
--- buggy_example.py
+++ buggy_example_fixed.py
@@ -4,8 +4,8 @@
 def calculate_moving_differences(numbers: list[int]) -> list[int]:
     """Return pairwise differences between consecutive elements."""
     differences: list[int] = []
-    for i in range(len(numbers)):
+    for i in range(len(numbers) - 1):
         differences.append(numbers[i + 1] - numbers[i])
     return differences

Apply and save suggested fix to separate file '.../examples/buggy_example_fixed.py'? [y/N]: y
Saved fixed file to: .../examples/buggy_example_fixed.py
Execute 'buggy_example_fixed.py' in an isolated subprocess to verify the fix? [y/N]: y

--- Verification Succeeded on Attempt 1 ---
Moving differences: [5, 7, 8]

Debugging report saved to: reports/buggy_example_report_20261203_175358.md
```

---

## Testing

The test suite uses mocked LLM clients and does not require live API keys:

```bash
pytest -v
```

---

## Security Limitations

- **Subprocess Is Not a Full Sandbox:** Scripts run in a separate local subprocess and temporary directory with API key environment variables stripped, **but** local Python subprocesses still share OS, filesystem, and network permissions with your user account. Only run code you trust.
- **Explicit Execution Consent:** AI-suggested fixes are never executed automatically without confirmation, even when `--auto_save` is enabled.
- **Untrusted External Context:** Internet search snippets are wrapped in `<untrusted_reference_context>` delimiters and treated strictly as passive reference hints.
- **Secret Redaction:** API keys are masked in logs (`SecretRedactingFilter`) and redacted from generated reports.

---

## Troubleshooting

- **`Missing API key for 'gemini'` / `No module named 'dotenv'`:** Ensure your `.venv` is activated (`.venv\Scripts\activate.bat` in CMD, `.\.venv\Scripts\Activate.ps1` in PowerShell, or `source .venv/bin/activate` on macOS/Linux) and `.env` exists in the project root.
- **`ModelDownloadApprovalError` (Hugging Face):** Approve the interactive prompt, set `HF_ALLOW_MODEL_DOWNLOAD=true`, or switch to `--llm_type gemini` / `--llm_type openai`.
- **Internet search notice / offline error:** Search failures never abort debugging; verify network access or `TAVILY_API_KEY` / `SERPER_API_KEY` if using paid search providers.

---

## License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

# AI-Powered Python Debugging Tool

An AI-powered command-line debugging assistant that executes Python files or project directories in controlled subprocesses, captures tracebacks and exit codes, diagnoses root causes using Large Language Models (**Google Gemini**, **OpenAI**, or optional local **Hugging Face** models), displays unified diffs for safe human review, and iteratively verifies fixes within a configurable retry limit.

---

## Key Features

- **Controlled Subprocess Execution:** Captures `stdout`, `stderr`, exit codes, and tracebacks with configurable timeouts (`--timeout`) and directory-scope guards.
- **Modular Multi-LLM Support:** Switch providers using `LLMFactory` and `--llm_type`:
  - **Google Gemini** (`google-genai` SDK) – default provider.
  - **OpenAI** (`openai` SDK).
  - **Hugging Face Transformers** – optional local inference with explicit download approval.
- **Human-in-the-Loop Safety:**
  - Never overwrites original source files by default. Fixes are saved to separate `*_fixed.py` files.
  - Never executes AI-generated code without user confirmation, even when `--auto_save` is enabled.
  - Displays root cause explanations and unified diffs (`difflib`) before saving or verifying fixes.
  - Verifies approved fixes in a temporary directory while stripping API keys from child environments.
- **Iterative Retry Loop:** Sends failed attempts and updated tracebacks back to the LLM, up to `--max_attempts` (default: `3`).
- **Optional Internet-Assisted Debugging:** Disabled by default. The `--enable_internet_search` option can query Stack Exchange (`api.stackexchange.com`), Tavily, or Serper and provide retrieved snippets as untrusted reference context.
- **Automated Debugging Reports:** Generates secret-redacted Markdown and JSON reports in `reports/`.

---

## Architecture

1. **CLI Layer (`src/cli/main.py`, `main.py`):** Parses and validates CLI options, loads `.env` configuration, sets up secret-redacting logging, and discovers target Python files.
2. **Core Orchestrator (`src/core/debugger.py`):** Coordinates initial execution, optional search lookup, LLM analysis, diff review, confirmation prompts, isolated verification, retries, and report generation.
3. **Execution Engine (`src/core/executor.py`):** Runs target scripts and temporary copies in subprocesses with timeout enforcement and sanitized environment variables.
4. **LLM Abstraction & Factory (`src/core/llm.py`, `src/core/llm_factory.py`, `src/llms/`):** Separates the core debugging workflow from provider-specific implementations (`GeminiLLM`, `OpenAILLM`, and `HuggingFaceLLM`).
5. **Prompts & Utilities (`src/prompts/debugging_prompt.py`, `src/core/utils.py`):** Builds structured JSON debugging prompts, validates responses, computes unified diffs, and redacts secrets.
6. **Internet Search (`src/internet/search.py`):** Removes local paths from error queries and handles network errors gracefully.

---

## Technology Stack

- **Language:** Python 3.11+ (tested on Python 3.14).
- **LLM SDKs:** `google-genai`, `openai`, optional `transformers` and `torch`.
- **Configuration & CLI:** `argparse`, `python-dotenv`, `logging`.
- **Execution & Diffing:** Python standard library (`subprocess`, `tempfile`, `difflib`, `ast`).
- **HTTP & Testing:** `requests`, `pytest`.

---

## Project Structure

```text
AI-Powered-Python-Debugger/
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
git clone https://github.com/kavitaa30/AI-Powered-Python-Debugger.git
cd AI-Powered-Python-Debugger
```

### 2. Create and Activate a Virtual Environment

**Windows Command Prompt (CMD):**

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, you can run:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Optional:** Install Hugging Face dependencies only if you plan to use local models.

```bash
pip install transformers torch
```

---

## Environment Variables & API Configuration

Create a local `.env` file from the provided template. The `.env` file is ignored by Git and should never be committed because it may contain API keys.

**Windows CMD:**

```cmd
copy .env.example .env
```

**Windows PowerShell:**

```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**

```bash
cp .env.example .env
```

### Environment Variables Reference

| Variable | Description | Default / Example |
|---|---|---|
| `GEMINI_API_KEY` | Google AI Studio API key (required for Gemini) | Empty |
| `OPENAI_API_KEY` | OpenAI API key (required for OpenAI) | Empty |
| `GEMINI_MODEL` | Gemini model ID | `gemini-3.5-flash-lite` |
| `OPENAI_MODEL` | OpenAI model ID | `gpt-4o-mini` |
| `LLM_PROVIDER` | Default LLM provider | `gemini` |
| `HUGGINGFACE_MODEL` | Hugging Face model repository ID | `Qwen/Qwen2.5-Coder-1.5B-Instruct` |
| `HF_ALLOW_MODEL_DOWNLOAD` | Allow uncached Hugging Face model downloads without prompting | `false` |
| `SEARCH_PROVIDER` | Search backend | `stackexchange` |
| `TAVILY_API_KEY` | Tavily API key (required when using Tavily) | Empty |
| `SERPER_API_KEY` | Serper API key (required when using Serper) | Empty |

### Getting a Gemini API Key

1. Visit [Google AI Studio](https://aistudio.google.com/).
2. Create an API key.
3. Add the key to your local `.env` file:

```env
GEMINI_API_KEY=your_key_here
```

Alternatively, set it for the current terminal session.

**CMD:**

```cmd
set GEMINI_API_KEY=your_key_here
```

**PowerShell:**

```powershell
$env:GEMINI_API_KEY="your_key_here"
```

**macOS / Linux:**

```bash
export GEMINI_API_KEY="your_key_here"
```

---

## Supported LLM Providers

1. **Google Gemini (`--llm_type gemini`):** Uses the official `google-genai` SDK for AI-powered debugging.
2. **OpenAI (`--llm_type openai`):** Uses the official `openai` SDK with JSON response formatting.
3. **Hugging Face (`--llm_type huggingface`):** Optional local inference using `transformers` and `torch`. Model requirements depend on the selected model. Large models may require several GB of disk space and substantial RAM, ideally with a CUDA-compatible GPU. Models are downloaded only when explicitly approved or when the configured download option permits it.

---

## Usage & CLI Options

| Flag | Description | Default |
|---|---|---|
| `--file` | Path to a single Python file to debug | `None` |
| `--code_dir` | Path to a Python project directory to debug | `None` |
| `--files_to_debug` | Specific Python files to debug | `None` |
| `--llm_type` | LLM provider (`gemini`, `openai`, `huggingface`) | `gemini` |
| `--max_attempts` | Maximum AI debugging retry attempts | `3` |
| `--timeout` | Subprocess execution timeout in seconds | `15` |
| `--enable_internet_search` | Enable external error lookup for additional context | `False` |
| `--search_provider` | Search backend (`stackexchange`, `tavily`, `serper`) | `stackexchange` |
| `--auto_save` | Save reviewed fixes to `*_fixed.py` without the save prompt; execution still requires confirmation | `False` |
| `--verbose` | Enable debug logging | `False` |

### Usage Examples

Debug the included example using Gemini:

```bash
python main.py --file examples/buggy_example.py --llm_type gemini
```

Use OpenAI:

```bash
python main.py --file examples/buggy_example.py --llm_type openai
```

Enable internet-assisted debugging:

```bash
python main.py --file examples/buggy_example.py --enable_internet_search
```

Debug a specific file inside a project directory:

```bash
python main.py --code_dir examples/sample_project --files_to_debug app.py
```

Debug all Python files in a directory:

```bash
python main.py --code_dir examples/sample_project --verbose
```

---

## Sample Debugging Output

The following example demonstrates the tool identifying an `IndexError`, explaining its root cause, suggesting a fix, and verifying the approved fix.

```text
============================================================
Debugging file: .../examples/buggy_example.py

SECURITY NOTICE: Python code is executed in a local subprocess,
NOT a full security sandbox. Only debug and run code you trust.
============================================================

--- Initial Execution Failed ---

Traceback (most recent call last):
  ...
IndexError: list index out of range

[Attempt 1/3] Requesting analysis from gemini...

--- Root Cause ---

The loop iterated up to len(numbers), causing an IndexError
when attempting to access numbers[i + 1] on the final element.

--- Unified Diff (Review Before Applying) ---

- for i in range(len(numbers)):
+ for i in range(len(numbers) - 1):

Apply and save suggested fix to a separate file? [y/N]: y

Execute the fixed file to verify the fix? [y/N]: y

--- Verification Succeeded on Attempt 1 ---

Moving differences: [5, 7, 8]

Debugging report saved to: reports/buggy_example_report_....md
```

---

## Testing

The test suite uses mocked LLM clients and does not require live API keys.

Run the tests with:

```bash
pytest -v
```

---

## Security Limitations

- **Subprocess Is Not a Full Sandbox:** Scripts run in separate local subprocesses and temporary directories with API key environment variables stripped. However, local Python subprocesses still share operating system, filesystem, and network permissions with your user account. Only run code you trust.
- **Explicit Execution Consent:** AI-suggested fixes are not executed without user confirmation, even when `--auto_save` is enabled.
- **Untrusted External Context:** Internet search snippets are treated as passive reference information and wrapped in `<untrusted_reference_context>` delimiters.
- **Secret Redaction:** API keys are masked in logs and redacted from generated reports.

---

## Troubleshooting

- **Missing API key for Gemini:** Ensure your `.venv` is activated and your `.env` file exists in the project root with a valid `GEMINI_API_KEY`.
- **No module named `dotenv`:** Activate your virtual environment and install dependencies using `pip install -r requirements.txt`.
- **Model download approval error (Hugging Face):** Approve the interactive prompt, configure `HF_ALLOW_MODEL_DOWNLOAD=true`, or switch to another supported provider.
- **Internet search errors:** Check your network connection and the relevant API key if using Tavily or Serper.

---

## License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.
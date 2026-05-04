# AI Resume Screener

Open-source toolkit to fetch job applications from Gmail, extract resume text, and score candidates with a **local LLM (Ollama)** and optional **Meta [TRIBE v2](https://github.com/facebookresearch/tribev2)** brain-style signals. Two entry points:

| Script | Use case |
|--------|----------|
| `resume_screener.py` | Lighter stack: Ollama + Gmail + SQLite. Good default. |
| `ultimate_screener.py` | Full pipeline: Ollama + TRIBE v2 + parallel scoring + exports. |

**License:** MIT (per file headers). **Do not commit** Google OAuth files or API tokens; use the example file below.

---

## Requirements

- **Windows** is tested; Linux/macOS should work with path/env adjustments.
- **Python 3.11** (recommended). Python 3.13 is often problematic for PyTorch / TRIBE.
- **Ollama** with a model such as `mistral` (`ollama pull mistral`).
- **Google Cloud** project with Gmail API enabled (for `--fetch` / `--auth` flows).
- Optional: **NVIDIA GPU** with enough VRAM for TRIBE + text models; otherwise use CPU (slower) or stick to `resume_screener.py`.

---

## Quick start

### 1. Clone and virtual environment

```powershell
cd "d:\path\to\AI-Resume-Screener"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -U pip
pip install -r requirements.txt
```

### 2. TRIBE v2 (only for `ultimate_screener.py`)

The `tribev2` directory is a local install of the TRIBE v2 package:

```powershell
cd tribev2
pip install -e .
cd ..
```

First run may download spaCy’s `en_core_web_lg` and Hugging Face weights (large one-time downloads).

### 3. Gmail OAuth

1. In [Google Cloud Console](https://console.cloud.google.com/apis/credentials), create an **OAuth 2.0 Client ID** (Desktop app).
2. Download the JSON and save it as **`credentials.json`** in the project root (same folder as the scripts).  
   Use `credentials.example.json` as a shape reference only — **replace** placeholders with your real client values from Google; **never** push `credentials.json` to git.
3. **Simple screener:** `python resume_screener.py --auth` then follow the browser flow.  
4. **Ultimate screener:** use `python ultimate_screener.py --init` (or the flow described in `--help`) to create `gmail_token.pickle` locally. That file is **gitignored**.

### 4. Hugging Face (gated or large models)

For gated models (e.g. Llama) or to avoid rate limits, set a token **only in your environment** (not in code):

```powershell
$env:HF_TOKEN = "hf_..."   # or HUGGING_FACE_HUB_TOKEN
huggingface-cli login      # optional alternative
```

The default text model is often an open model (e.g. Qwen 1.5B Instruct) so you can run without a token; set `SCREENER_TRIBE_TEXT_MODEL` if you need a different checkpoint (see `ultimate_screener.py` and env list below).

### 5. Configure the job description

Edit **`JD_CONTEXT`** inside `resume_screener.py` (and any prompts in `ultimate_screener.py` if you customize there) so scores match **your** role, company, and must-haves.

### 6. Run

**Resume screener (Ollama-only path):**

```powershell
python resume_screener.py --init-db          # first time DB
python resume_screener.py --fetch-new       # pull labeled Gmail messages
python resume_screener.py --score           # score with Ollama
python resume_screener.py --top-15
python resume_screener.py --export csv
```

**Ultimate screener:**

```powershell
python ultimate_screener.py --help
python ultimate_screener.py --fetch
python ultimate_screener.py --score
python ultimate_screener.py --top-15
python ultimate_screener.py --export csv
```

SQLite database file (local, gitignored by default): **`screener_candidates.db`**.

---

## Environment variables (`ultimate_screener.py`)

| Variable | Purpose |
|----------|---------|
| `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` | Hugging Face access for gated/private models |
| `SCREENER_HF_HOME` | Custom Hugging Face cache directory |
| `SCREENER_USE_DEFAULT_HF_CACHE=1` | Use default user HF cache instead of project `hf_cache` |
| `SCREENER_TRIBE_TEXT_MODEL` | Override TRIBE text encoder model ID |
| `SCREENER_TRIBE_FULL_TEXT_MODEL=1` | Use full-size text model when you have RAM/VRAM |
| `SCREENER_TRIBE_TEXT_BATCH_SIZE` | Batch size for TRIBE text encoder on GPU |
| `SCREENER_ALLOW_GATED_LLAMA=1` | Allow gated Llama checkpoints when you have HF access |

---

## Optional tools

- **`validate_setup.py`** — sanity-check Python deps, Ollama, and OAuth files.
- **`generate_mock_candidates.py`** — seed SQLite with fake applicants (no Gmail).
- **`live_brain_view.py`** — live dashboard while scoring writes `live_state/current_candidate.json` during `--score`.

---

## Troubleshooting (Windows)

- **`WinError 1455` (paging file too small)** when loading PyTorch: increase Windows virtual memory / page file, close heavy apps, run scoring in a plain terminal.
- **`TOKENIZERS_PARALLELISM`**: already mitigated in `ultimate_screener.py` for Windows.
- **TRIBE import errors**: install `tribev2` with `pip install -e ./tribev2` and match Python 3.11.

---

## Security checklist before making the repo public

- [ ] No `credentials.json` or `gmail_token.pickle` in the tree  
- [ ] No API keys or HF tokens in source (use env vars only)  
- [ ] `.gitignore` covers secrets and local DB/cache  

---

Contributions and issues welcome via GitHub.

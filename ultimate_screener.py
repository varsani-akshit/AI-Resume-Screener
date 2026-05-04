#!/usr/bin/env python3
"""
Ultimate Resume Screener v2.0
─────────────────────────────────────────────────────────────────────────

Combines Mistral 7B (technical fit) + Meta TRIBE v2 (neuroscience-based
signals) + optional parallel GPU processing for resume screening.

Models:
  • Mistral 7B: Technical assessment + intent detection
  • TRIBE v2: Brain-informed scoring (optional)
  • Parallel: Both can run together when GPU allows

Usage:
  python ultimate_screener.py --fetch           # Get Gmail emails
  python ultimate_screener.py --score           # Score all candidates
  python ultimate_screener.py --compare-brain   # Compare TRIBE vs your past hires
  python ultimate_screener.py --top-15          # Show top 15
  python ultimate_screener.py --export csv      # Export results

License: MIT
"""

import os
import sys

# Avoid extra process pools in tokenizers; TRIBE DataLoader must use num_workers=0 on Windows.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _redirect_hf_home_if_requested() -> None:
    """Keep Hugging Face cache under the project on Windows (avoids C: user profile quota).

    huggingface_hub defaults to %USERPROFILE%\\.cache\\huggingface, usually on C:.
    Precedence:
    1. HF_HOME already set → leave it.
    2. SCREENER_HF_HOME → use that path.
    3. Windows: <this_repo>/hf_cache and set TEMP/TMP to <this_repo>/tmp (staging uses temp).
    Set SCREENER_USE_DEFAULT_HF_CACHE=1 to keep the normal user cache on C:.
    """
    if os.environ.get("SCREENER_USE_DEFAULT_HF_CACHE", "").strip() == "1":
        return
    if (os.environ.get("HF_HOME") or "").strip():
        return
    user_hf = os.environ.get("SCREENER_HF_HOME", "").strip()
    if user_hf:
        root = os.path.abspath(os.path.expanduser(user_hf))
        os.makedirs(root, exist_ok=True)
        os.environ["HF_HOME"] = root
        return

    if os.name != "nt":
        return
    project_root = os.path.dirname(os.path.abspath(__file__))
    hf_root = os.path.join(project_root, "hf_cache")
    os.makedirs(hf_root, exist_ok=True)
    os.environ["HF_HOME"] = hf_root
    tmp_root = os.path.join(project_root, "tmp")
    os.makedirs(tmp_root, exist_ok=True)
    os.environ["TEMP"] = tmp_root
    os.environ["TMP"] = tmp_root


_redirect_hf_home_if_requested()

_EXCA_WINDOWS_PID_PATCHED = False


def _patch_exca_windows_pid_liveness() -> None:
    """exca's inflight cache uses os.kill(pid, 0) for liveness; that is POSIX-only (WinError 87 on Windows)."""
    global _EXCA_WINDOWS_PID_PATCHED
    if os.name != "nt" or _EXCA_WINDOWS_PID_PATCHED:
        return
    try:
        import exca.cachedict.inflight as _inflight_mod
    except ImportError:
        return

    def _is_pid_alive_nt(pid: int) -> bool:
        try:
            pid_i = int(pid)
        except (TypeError, ValueError):
            return False
        if pid_i <= 0:
            return False
        import ctypes

        k32 = ctypes.windll.kernel32
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, ctypes.c_uint32(pid_i))
        if handle:
            k32.CloseHandle(handle)
            return True
        err = k32.GetLastError()
        return err == 5  # ERROR_ACCESS_DENIED: process exists

    _inflight_mod._is_pid_alive = _is_pid_alive_nt
    _EXCA_WINDOWS_PID_PATCHED = True


_NEURALSET_HF_LOWMEM_PATCHED = False


def _patch_neuralset_huggingface_low_memory_load() -> None:
    """neuralset loads HF models without low_cpu_mem_usage; peak RAM spikes can trigger WinError 1455."""
    global _NEURALSET_HF_LOWMEM_PATCHED
    if _NEURALSET_HF_LOWMEM_PATCHED:
        return
    try:
        from neuralset.extractors.text import HuggingFaceText
    except ImportError:
        return
    _orig = HuggingFaceText._load_model

    def _load_model_lowmem(self, **kwargs):  # type: ignore[no-untyped-def]
        import torch

        if self.device != "accelerate":
            kwargs.setdefault("low_cpu_mem_usage", True)
            if torch.cuda.is_available():
                kwargs.setdefault("torch_dtype", torch.float16)
        return _orig(self, **kwargs)

    HuggingFaceText._load_model = _load_model_lowmem  # type: ignore[method-assign]
    _NEURALSET_HF_LOWMEM_PATCHED = True


def _ensure_huggingface_token() -> None:
    """Use HF_TOKEN or HUGGING_FACE_HUB_TOKEN from the environment for gated models."""
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if tok:
        os.environ["HF_TOKEN"] = tok
        os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", tok)


_ensure_huggingface_token()

import json
import sqlite3
import argparse
import pickle
import io
import requests
import threading
import time
import shutil
from pathlib import Path
from typing import Dict, List, Any, Tuple
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict

# Optional imports with graceful fallback
try:
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from google.api_core.exceptions import GoogleAPIError
    from google.auth.transport.requests import Request
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError
    HAS_GMAIL = True
except ImportError:
    HAS_GMAIL = False
    print("⚠️  Gmail integration disabled (google auth not installed)")

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

# TRIBE v2 (lazy class handle — actual import happens in load_tribe_model).
TribeModel = None  # type: ignore[misc, assignment]
HAS_TRIBE: bool | None = None


def _import_tribe_model_class():
    """Import TribeModel once. Avoid treating OSError/memory as 'not installed'."""
    global TribeModel, HAS_TRIBE
    if HAS_TRIBE is True and TribeModel is not None:
        return TribeModel
    try:
        from tribev2.demo_utils import TribeModel as _TM

        TribeModel = _TM
        HAS_TRIBE = True
        CONFIG["tribe"]["enabled"] = True
        return _TM
    except ImportError as e:
        TribeModel = None
        HAS_TRIBE = False
        CONFIG["tribe"]["enabled"] = False
        print("TRIBE v2 not installed (import error).")
        print(f"  Details: {e}")
        print("  Install: https://github.com/facebookresearch/tribev2")
        return None
    except OSError as e:
        TribeModel = None
        HAS_TRIBE = False
        CONFIG["tribe"]["enabled"] = False
        print("TRIBE v2 failed to import (often WinError 1455: page file too small).")
        print(f"  Details: {e}")
        print("  Fix: Windows Settings > System > About > Advanced system settings >")
        print("       Performance Settings > Advanced > Virtual memory (increase page file).")
        return None

# Ensure uvx can be resolved by subprocesses inside tribev2 on Windows.
if os.name == "nt" and shutil.which("uvx") is None:
    py_scripts = Path(sys.executable).parent / "Scripts"
    if py_scripts.exists():
        os.environ["PATH"] = f"{py_scripts};{os.environ.get('PATH', '')}"

# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

CONFIG = {
    'database': Path('screener_candidates.db'),
    'gmail_creds': Path('credentials.json'),
    'gmail_token': Path('gmail_token.pickle'),
    'gmail_label': 'Applicants',
    
    'ollama': {
        'endpoint': 'http://localhost:11434/api/generate',
        'model': 'mistral',
        'timeout': 120,
    },
    
    'tribe': {
        'enabled': False,  # set True in _import_tribe_model_class() on success
        'model': 'tribe_v2_high_res',
        'timeout': 30,
    },
    
    'scoring': {
        'degree_weight': 0.20,
        'ml_exp_weight': 0.50,
        'intent_weight': 0.30,
        'tribe_weight': 0.25,  # TRIBE influences final score
    },
    
    'parallelization': {
        'max_workers': 2,  # RTX 4060 can handle 2 concurrent Mistral runs
        'tribe_parallel': True,  # Run TRIBE in parallel with Mistral
    },
    'live_state_file': Path('live_state/current_candidate.json'),
}

# ═══════════════════════════════════════════════════════════════════════════
# DATA STRUCTURES
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class MistralScores:
    """Technical assessment from Mistral 7B"""
    degree: float
    ml_experience: float
    personalization: float
    overall: float
    
    degree_reason: str = ""
    ml_reason: str = ""
    personal_reason: str = ""
    overall_reason: str = ""

@dataclass
class TRIBEAnalysis:
    """Neuroscience-based analysis from TRIBE v2"""
    authenticity: float  # Is their interest genuine?
    clarity: float  # How clearly do they think/communicate?
    engagement: float  # How engaged/passionate?
    prediction: str  # What would brain predict about them?
    
    raw_response: str = ""

@dataclass
class CandidateScore:
    """Complete candidate scoring"""
    id: int
    name: str
    email: str
    
    mistral: MistralScores
    tribe: TRIBEAnalysis
    
    # Final scores
    brain_score: float  # TribeV2 Brain Score (Akshit)
    technical_score: float  # Skill Fit score from Mistral
    final_score: float  # Combined final score
    
    # Comparison
    brain_vs_tech_diff: float  # Difference between brain and technical
    recommendation: str  # INTERVIEW/MAYBE/REJECT
    
    timestamp: str = ""

# ═══════════════════════════════════════════════════════════════════════════
# DATABASE
# ═══════════════════════════════════════════════════════════════════════════

def init_database():
    """Initialize SQLite database with enhanced schema for TRIBE."""
    conn = sqlite3.connect(CONFIG['database'])
    c = conn.cursor()
    
    c.execute('''
        CREATE TABLE IF NOT EXISTS candidates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            gmail_id TEXT UNIQUE,
            name TEXT,
            email TEXT,
            subject TEXT,
            application_date TEXT,
            resume_text TEXT,
            cover_note TEXT,
            
            -- MISTRAL SCORES
            mistral_degree REAL DEFAULT -1,
            mistral_ml REAL DEFAULT -1,
            mistral_intent REAL DEFAULT -1,
            mistral_overall REAL DEFAULT -1,
            mistral_reason TEXT,
            
            -- TRIBE SCORES
            tribe_authenticity REAL DEFAULT -1,
            tribe_clarity REAL DEFAULT -1,
            tribe_engagement REAL DEFAULT -1,
            tribe_prediction TEXT,
            tribe_raw_response TEXT,
            
            -- FINAL SCORES
            brain_score REAL DEFAULT -1,
            technical_score REAL DEFAULT -1,
            final_score REAL DEFAULT -1,
            brain_vs_tech_diff REAL DEFAULT -1,
            recommendation TEXT,
            
            -- METADATA
            scored_at TEXT,
            status TEXT DEFAULT 'new',
            rank INTEGER,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Table to track your actual hiring decisions (for brain comparison)
    c.execute('''
        CREATE TABLE IF NOT EXISTS your_decisions (
            id INTEGER PRIMARY KEY,
            candidate_id INTEGER UNIQUE,
            hired INTEGER,  -- 1 if hired, 0 if not
            interview_feedback TEXT,
            predicted_by_tribe REAL,  -- What TRIBE predicted
            actual_performance_score REAL,  -- How they actually performed
            
            FOREIGN KEY(candidate_id) REFERENCES candidates(id)
        )
    ''')
    
    conn.commit()
    conn.close()
    print("✅ Database initialized")

def get_db():
    """Get database connection."""
    conn = sqlite3.connect(CONFIG['database'])
    conn.row_factory = sqlite3.Row
    return conn


def live_state_path() -> Path:
    """Absolute path to live JSON (same folder as this script when relative)."""
    p = CONFIG["live_state_file"]
    if not p.is_absolute():
        p = Path(__file__).resolve().parent / p
    return p


def write_live_state(payload: Dict[str, Any]):
    """Write live scoring state for external visualizer."""
    state_path = live_state_path()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with open(state_path, 'w', encoding='utf-8') as f:
        # Compact JSON: brain_map can have tens of thousands of floats.
        json.dump(payload, f, separators=(",", ":"))


def _extract_brain_map_from_raw(raw: str | None) -> list[float] | None:
    if not raw or not isinstance(raw, str):
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    bm = data.get("brain_map")
    if isinstance(bm, list) and bm:
        return [float(x) for x in bm]
    return None

# ═══════════════════════════════════════════════════════════════════════════
# GMAIL INTEGRATION
# ═══════════════════════════════════════════════════════════════════════════

def setup_gmail():
    """Setup Gmail OAuth."""
    if not HAS_GMAIL:
        print("❌ Gmail integration disabled. Install: pip install google-auth-oauthlib google-api-python-client")
        return None
    
    SCOPES = ['https://www.googleapis.com/auth/gmail.readonly']
    
    if not CONFIG['gmail_creds'].exists():
        print(f"❌ {CONFIG['gmail_creds']} not found")
        print("Download from Google Cloud Console: https://console.cloud.google.com")
        return None
    
    creds = None
    if CONFIG['gmail_token'].exists():
        with open(CONFIG['gmail_token'], 'rb') as token:
            creds = pickle.load(token)
    
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                CONFIG['gmail_creds'], SCOPES
            )
            creds = flow.run_local_server(port=0)
        
        with open(CONFIG['gmail_token'], 'wb') as token:
            pickle.dump(creds, token)
    
    print("✅ Gmail authenticated")
    return build('gmail', 'v1', credentials=creds)

def _extract_text_and_pdfs(service, user_id: str, msg_id: str, payload: Dict[str, Any]) -> Tuple[str, str]:
    """Extract plain text body and PDF attachment text from a Gmail payload."""
    import base64
    try:
        from PyPDF2 import PdfReader
    except Exception:
        PdfReader = None

    text_parts: List[str] = []
    pdf_text_parts: List[str] = []

    def walk(part: Dict[str, Any]):
        mime = part.get('mimeType', '')
        filename = part.get('filename', '') or ''
        body = part.get('body', {}) or {}

        # Plain text body
        if mime == 'text/plain' and body.get('data'):
            try:
                decoded = base64.urlsafe_b64decode(body['data']).decode(errors='ignore')
                if decoded.strip():
                    text_parts.append(decoded.strip())
            except Exception:
                pass

        # PDF attachments
        is_pdf = mime == 'application/pdf' or filename.lower().endswith('.pdf')
        if is_pdf and PdfReader is not None:
            data_bytes = None
            if body.get('attachmentId'):
                try:
                    attachment = service.users().messages().attachments().get(
                        userId=user_id, messageId=msg_id, id=body['attachmentId']
                    ).execute()
                    if attachment.get('data'):
                        data_bytes = base64.urlsafe_b64decode(attachment['data'])
                except Exception:
                    data_bytes = None
            elif body.get('data'):
                try:
                    data_bytes = base64.urlsafe_b64decode(body['data'])
                except Exception:
                    data_bytes = None

            if data_bytes:
                try:
                    reader = PdfReader(io.BytesIO(data_bytes))
                    pages = []
                    for p in reader.pages:
                        pages.append(p.extract_text() or "")
                    extracted = "\n".join(pages).strip()
                    if extracted:
                        pdf_text_parts.append(extracted)
                except Exception:
                    pass

        # Recursively walk multipart payloads
        for child in part.get('parts', []) or []:
            walk(child)

    walk(payload)

    body_text = "\n\n".join([t for t in text_parts if t]).strip()
    resume_text = "\n\n".join([t for t in pdf_text_parts if t]).strip()
    return body_text, resume_text

def fetch_applications(limit: int = 150):
    """Fetch applications from Gmail."""
    if not HAS_GMAIL:
        print("Gmail disabled")
        return
    
    # Ensure DB/tables exist before fetch (prevents "no such table: candidates")
    init_database()

    service = setup_gmail()
    if not service:
        return
    
    print(f"\n📧 Fetching from label: '{CONFIG['gmail_label']}'")
    
    try:
        # Get label ID
        labels = service.users().labels().list(userId='me').execute().get('labels', [])
        label_id = next((l['id'] for l in labels if l['name'] == CONFIG['gmail_label']), None)
        
        if not label_id:
            print(f"❌ Label '{CONFIG['gmail_label']}' not found")
            return
        
        # Fetch messages
        results = service.users().messages().list(
            userId='me',
            labelIds=[label_id],
            maxResults=limit
        ).execute()
        
        messages = results.get('messages', [])
        print(f"📬 Found {len(messages)} applications")
        
        conn = get_db()
        c = conn.cursor()
        
        for idx, msg_info in enumerate(messages, 1):
            msg_id = msg_info['id']
            
            # Check if exists
            c.execute('SELECT id FROM candidates WHERE gmail_id = ?', (msg_id,))
            if c.fetchone():
                print(f"  [{idx}] ⏭️  Already in DB")
                continue
            
            # Fetch full message
            message = service.users().messages().get(
                userId='me', id=msg_id, format='full'
            ).execute()
            
            headers = message['payload']['headers']
            subject = next((h['value'] for h in headers if h['name'] == 'Subject'), 'N/A')
            sender = next((h['value'] for h in headers if h['name'] == 'From'), 'N/A')
            date = next((h['value'] for h in headers if h['name'] == 'Date'), datetime.now().isoformat())
            
            # Extract email text and resume PDF text
            body, resume_text = _extract_text_and_pdfs(
                service=service,
                user_id='me',
                msg_id=msg_id,
                payload=message.get('payload', {})
            )
            
            # Store
            c.execute('''
                INSERT INTO candidates 
                (gmail_id, name, email, subject, application_date, resume_text, cover_note)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                msg_id,
                sender.split('<')[0].strip() if '<' in sender else sender,
                sender.split('<')[1].split('>')[0] if '<' in sender else '',
                subject,
                date,
                resume_text,
                body
            ))
            
            print(f"  [{idx}] ✅ {sender[:50]}")
        
        conn.commit()
        conn.close()
        print(f"✅ Fetched {len(messages)} applications")
        
    except Exception as e:
        print(f"❌ Error: {e}")

# ═══════════════════════════════════════════════════════════════════════════
# MISTRAL 7B SCORING
# ═══════════════════════════════════════════════════════════════════════════

def call_ollama(prompt: str) -> str:
    """Call Mistral 7B via Ollama."""
    try:
        response = requests.post(
            CONFIG['ollama']['endpoint'],
            json={
                "model": CONFIG['ollama']['model'],
                "prompt": prompt,
                "stream": False,
                "temperature": 0.3,
            },
            timeout=CONFIG['ollama']['timeout']
        )

        if response.status_code != 200:
            raise RuntimeError(
                f"Ollama HTTP {response.status_code}: {response.text[:800]}"
            )
        data = response.json()
        if "response" not in data:
            raise RuntimeError(f"Unexpected Ollama JSON (no 'response' key): {data!r}"[:900])
        return str(data["response"]).strip()

    except requests.exceptions.ConnectionError as e:
        raise RuntimeError(
            "Cannot reach Ollama. Start the server (e.g. ollama serve) and ensure "
            f"{CONFIG['ollama']['endpoint']} is reachable."
        ) from e

def score_with_mistral(resume: str, cover: str) -> MistralScores:
    """Score candidate with Mistral 7B."""
    
    # Degree check
    prompt_degree = f"""
    RESUME:
    {resume[:2000]}
    
    Question: Is candidate graduating 2026+? CS/Data Science field?
    Score 0-100 and explain briefly (1 sentence).
    Format: SCORE: XX | REASON: ...
    """
    
    resp_degree = call_ollama(prompt_degree)
    try:
        score_degree = int(resp_degree.split("SCORE:")[1].split("|")[0].strip())
        reason_degree = (
            resp_degree.split("REASON:")[1].strip()
            if "REASON:" in resp_degree
            else resp_degree
        )
    except (IndexError, ValueError) as e:
        raise RuntimeError(
            f"Could not parse degree score from Mistral output: {resp_degree[:600]!r}"
        ) from e

    # ML Experience
    prompt_ml = f"""
    RESUME:
    {resume[:2500]}
    
    Question: Real Python + ML projects + LLMs + shipped work?
    Score 0-100 (1 sentence).
    Format: SCORE: XX | REASON: ...
    """
    
    resp_ml = call_ollama(prompt_ml)
    try:
        score_ml = int(resp_ml.split("SCORE:")[1].split("|")[0].strip())
        reason_ml = (
            resp_ml.split("REASON:")[1].strip()
            if "REASON:" in resp_ml
            else resp_ml
        )
    except (IndexError, ValueError) as e:
        raise RuntimeError(
            f"Could not parse ML score from Mistral output: {resp_ml[:600]!r}"
        ) from e

    # Intent/Personalization
    prompt_intent = f"""
    EMAIL/COVER NOTE:
    {cover[:1500]}
    
    Question: Research on company + genuine interest OR template?
    Score 0-100 (1 sentence).
    Format: SCORE: XX | REASON: ...
    """
    
    resp_intent = call_ollama(prompt_intent)
    try:
        score_intent = int(resp_intent.split("SCORE:")[1].split("|")[0].strip())
        reason_intent = (
            resp_intent.split("REASON:")[1].strip()
            if "REASON:" in resp_intent
            else resp_intent
        )
    except (IndexError, ValueError) as e:
        raise RuntimeError(
            f"Could not parse intent score from Mistral output: {resp_intent[:600]!r}"
        ) from e
    
    # Overall
    overall = (
        score_degree * 0.2 +
        score_ml * 0.5 +
        score_intent * 0.3
    )
    
    return MistralScores(
        degree=score_degree,
        ml_experience=score_ml,
        personalization=score_intent,
        overall=overall,
        degree_reason=reason_degree,
        ml_reason=reason_ml,
        personal_reason=reason_intent,
        overall_reason=f"Degree: {score_degree}, ML: {score_ml}, Intent: {score_intent}"
    )

# ═══════════════════════════════════════════════════════════════════════════
# TRIBE V2 SCORING
# ═══════════════════════════════════════════════════════════════════════════

def _combined_tribe_text(resume_text: str, cover_note: str) -> str:
    """Merge email/cover and PDF resume text for TRIBE (read-only text pipeline)."""
    c = (cover_note or "").strip()
    r = (resume_text or "").strip()
    parts: list[str] = []
    if c:
        parts.append("--- EMAIL / COVER ---\n" + c)
    if r:
        parts.append("--- RESUME (PDF TEXT) ---\n" + r)
    return "\n\n".join(parts) if parts else ""


def _build_tribe_events_from_text(cover: str, max_words: int = 1000):
    """Build Text + Word events for TribeModel without TTS (HF text extractor expects Word rows)."""
    import pandas as pd
    from neuralset.events.utils import standardize_events
    from neuralset.events.transforms import AddSentenceToWords, AddContextToWords, RemoveMissing

    words = (cover or "").split()
    if not words:
        words = ["."]
    words = words[:max_words]
    sec_per_word = 0.12
    total_dur = len(words) * sec_per_word
    full_plain = " ".join(words)

    rows = [
        {
            "type": "Text",
            "text": full_plain,
            "start": 0.0,
            "duration": max(total_dur, 0.5),
            "timeline": "default",
            "subject": "default",
            "language": "en",
        }
    ]
    t = 0.0
    for w in words:
        wt = (w or ".").strip() or "."
        rows.append({
            "type": "Word",
            "text": wt,
            "start": t,
            "duration": sec_per_word,
            "timeline": "default",
            "subject": "default",
            "language": "en",
            "modality": "read",
        })
        t += sec_per_word

    events = standardize_events(pd.DataFrame(rows))
    for tf in (
        AddSentenceToWords(max_unmatched_ratio=0.15),
        AddContextToWords(sentence_only=False, max_context_len=1024, split_field=""),
        RemoveMissing(),
    ):
        events = tf(events)
    return standardize_events(events, auto_fill=False)


def _ensure_real_tribe_checkpoint(weights_dir: Path) -> None:
    """Replace Git LFS pointer files with real TRIBE weights from Hugging Face if needed."""
    from huggingface_hub import hf_hub_download

    weights_dir.mkdir(parents=True, exist_ok=True)
    min_ckpt_bytes = 1_000_000
    ckpt = weights_dir / "best.ckpt"
    if not ckpt.is_file() or ckpt.stat().st_size < min_ckpt_bytes:
        print(
            "TRIBE checkpoint missing or too small (often a Git LFS pointer). "
            "Downloading best.ckpt from facebook/tribev2..."
        )
        hf_hub_download(
            repo_id="facebook/tribev2",
            filename="best.ckpt",
            local_dir=str(weights_dir),
        )
    cfg = weights_dir / "config.yaml"
    if not cfg.is_file():
        print("Downloading config.yaml from facebook/tribev2...")
        hf_hub_download(
            repo_id="facebook/tribev2",
            filename="config.yaml",
            local_dir=str(weights_dir),
        )


def _tribe_default_gpu_text_batch(text_model: str) -> int:
    """Conservative defaults for ~8GB VRAM when Ollama may also use the GPU."""
    m = text_model.lower()
    if "0.5b" in m:
        return 16
    if "1.5b" in m:
        return 4
    if "3b" in m or "7b" in m:
        return 1
    return 4


def load_tribe_model():
    """Load TRIBE v2 weights and return an inference model (required for scoring)."""
    TM = _import_tribe_model_class()
    if TM is None:
        raise RuntimeError(
            "TRIBE v2 is not installed or failed to import. "
            "Install from https://github.com/facebookresearch/tribev2 and use Python 3.11 venv."
        )

    try:
        _patch_exca_windows_pid_liveness()
        _patch_neuralset_huggingface_low_memory_load()
        import pathlib
        from huggingface_hub import snapshot_download

        weights = Path("tribev2_weights")
        _ensure_real_tribe_checkpoint(weights)
        if (weights / "best.ckpt").exists() and (weights / "config.yaml").exists():
            local_dir = weights.resolve()
        else:
            local_dir = Path(
                snapshot_download(repo_id="facebook/tribev2", local_dir="tribev2_weights")
            )

        # Critical on Windows: bundled config uses data.num_workers: 20, which spawns
        # multiprocessing workers. Each worker re-imports this script and reloads PyTorch
        # (WinError 1455 / paging file exhaustion).
        infer_updates: dict = {"data.num_workers": 0}
        if os.name == "nt":
            infer_updates["data.batch_size"] = 4

        # Default tribev2 config uses meta-llama/Llama-3.2-3B (gated on Hugging Face — 401/403 if
        # you lack Meta approval on that HF repo). Use open weights unless user explicitly allows Llama.
        _default_big = "Qwen/Qwen2.5-1.5B-Instruct"
        _default_small = "Qwen/Qwen2.5-0.5B-Instruct"
        _default_open_text = _default_big
        if os.name == "nt":
            try:
                import torch

                _nt_cpu = not torch.cuda.is_available()
            except ImportError:
                _nt_cpu = True
            if _nt_cpu and os.environ.get("SCREENER_TRIBE_FULL_TEXT_MODEL", "").strip() != "1":
                _default_open_text = _default_small
        raw_override = os.environ.get("SCREENER_TRIBE_TEXT_MODEL")
        if raw_override is not None:
            raw_override = raw_override.strip() or None
        if raw_override is None:
            text_model = _default_open_text
        else:
            text_model = raw_override
        allow_llama = os.environ.get("SCREENER_ALLOW_GATED_LLAMA", "").strip() == "1"
        if text_model.startswith("meta-llama/") and not allow_llama:
            print(
                "TRIBE text encoder: meta-llama is gated on Hugging Face (403 without approval). "
                f"Switching to {_default_open_text}. "
                "To use Llama after HF approves you: set SCREENER_ALLOW_GATED_LLAMA=1 and "
                "SCREENER_TRIBE_TEXT_MODEL=meta-llama/Llama-3.2-3B, then huggingface-cli login."
            )
            text_model = _default_open_text
        _cuda_available = False
        try:
            import torch

            _cuda_available = bool(torch.cuda.is_available())
        except ImportError:
            pass
        if (
            os.name == "nt"
            and raw_override is None
            and text_model == _default_small
            and not _cuda_available
        ):
            print(
                "TRIBE text encoder: Windows CPU — using Qwen2.5-0.5B to cut RAM/page-file use "
                "(WinError 1455). Set SCREENER_TRIBE_FULL_TEXT_MODEL=1 for 1.5B if you have headroom."
            )
        infer_updates["data.text_feature.model_name"] = text_model
        # 'force' recomputes text features; valid modes are cached | force | read-only (not 'retry').
        infer_updates["data.text_feature.infra.mode"] = "force"
        infer_updates["data.text_feature.infra.min_samples_per_job"] = 1

        try:
            import torch

            if torch.cuda.is_available():
                infer_updates["data.text_feature.device"] = "cuda"
                bs_env = os.environ.get("SCREENER_TRIBE_TEXT_BATCH_SIZE", "").strip()
                if bs_env:
                    infer_updates["data.text_feature.batch_size"] = max(1, int(bs_env))
                else:
                    infer_updates["data.text_feature.batch_size"] = _tribe_default_gpu_text_batch(
                        text_model
                    )
                print(
                    f"TRIBE text encoder: device=cuda, batch_size="
                    f"{infer_updates['data.text_feature.batch_size']}, "
                    f"GPU={torch.cuda.get_device_name(0)}"
                )
            else:
                infer_updates["data.text_feature.device"] = "cpu"
                infer_updates["data.text_feature.batch_size"] = 2
                print(
                    "TRIBE text encoder: device=cpu — PyTorch does not see CUDA, so Qwen runs on CPU "
                    "(very slow). Install the CUDA build of PyTorch for your RTX card: "
                    "https://pytorch.org/get-started/locally/ "
                    '(e.g. pip install torch --index-url https://download.pytorch.org/whl/cu124)'
                )
        except ImportError:
            infer_updates["data.text_feature.device"] = "cpu"
            infer_updates["data.text_feature.batch_size"] = 2

        old_posix = pathlib.PosixPath
        pathlib.PosixPath = pathlib.WindowsPath
        try:
            model = TM.from_pretrained(
                str(local_dir),
                cache_folder="./tribev2_cache",
                config_update=infer_updates,
            )
        finally:
            pathlib.PosixPath = old_posix

        print("TRIBE v2 loaded (DataLoader workers=0; safe for Windows).")
        print(f"TRIBE text encoder model: {text_model or '(config default)'}")
        print(
            "Tip: override GPU batch with SCREENER_TRIBE_TEXT_BATCH_SIZE "
            "(lower if CUDA OOM; raise if VRAM headroom)."
        )
        return model
    except Exception as e:
        raise RuntimeError(f"Could not load TRIBE v2: {e}") from e


def score_with_tribe(brain_text: str, tribe_model) -> TRIBEAnalysis:
    """Score candidate with TRIBE v2 from plain text (cover + resume). Requires loaded tribe_model."""
    if tribe_model is None:
        raise RuntimeError("TRIBE model is not loaded; scoring cannot continue.")

    _patch_exca_windows_pid_liveness()
    _patch_neuralset_huggingface_low_memory_load()
    try:
        import numpy as np

        try:
            events = _build_tribe_events_from_text(brain_text or "")
            preds, _segments = tribe_model.predict(events=events)
        except Exception as direct_events_error:
            raise RuntimeError(
                f"TRIBE text-event pipeline failed: {direct_events_error}"
            ) from direct_events_error

        arr = np.asarray(preds)
        if arr.size == 0:
            raise RuntimeError("TRIBE returned no predictions (empty output).")

        mean_abs = float(np.mean(np.abs(arr)))
        std_val = float(np.std(arr))
        peak_val = float(np.max(np.abs(arr)))

        # Map model outputs to 0-100 stable ranges via tanh compression.
        authenticity = float(np.clip(50 + 50 * np.tanh(mean_abs), 0, 100))
        clarity = float(np.clip(50 + 50 * np.tanh(std_val), 0, 100))
        engagement = float(np.clip(50 + 50 * np.tanh(peak_val), 0, 100))
        avg_score = (authenticity + clarity + engagement) / 3
        prediction = "STRONG_YES" if avg_score >= 70 else ("MAYBE" if avg_score >= 55 else "WEAK")

        return TRIBEAnalysis(
            authenticity=authenticity,
            clarity=clarity,
            engagement=engagement,
            prediction=prediction,
            raw_response=json.dumps({
                "mean_abs": mean_abs,
                "std": std_val,
                "peak_abs": peak_val,
                # Averaged cortical activation map for live visualization.
                "brain_map": np.mean(arr, axis=0).astype(float).tolist()
            })
        )
    
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(f"TRIBE analysis failed: {e}") from e

# ═══════════════════════════════════════════════════════════════════════════
# PARALLEL SCORING
# ═══════════════════════════════════════════════════════════════════════════

def score_candidate_parallel(candidate_id: int, name: str, email: str, 
                            resume: str, cover: str, tribe_model) -> CandidateScore:
    """
    Score candidate using both Mistral and TRIBE in parallel.
    This tests: Does TRIBE predict YOUR brain's decisions?
    """
    
    print("\n" + "-" * 92)
    print(f"Candidate: {name} | {email}")
    print("-" * 92)
    
    # Run both models in parallel using threads
    mistral_result = None
    tribe_result = None
    
    def run_mistral():
        nonlocal mistral_result
        print("Running Skill Fit model (Mistral)...")
        mistral_result = score_with_mistral(resume, cover)
    
    def run_tribe():
        nonlocal tribe_result
        print("Running TribeV2 Brain model...")
        tribe_input = _combined_tribe_text(resume, cover)
        tribe_result = score_with_tribe(tribe_input, tribe_model)
    
    # Windows + CPU: parallel threads still overlap TRIBE (PyTorch) with Mistral work; peak commit
    # can exceed a small page file (WinError 1455). Sequential lowers peak RAM slightly.
    if os.name == "nt":
        run_mistral()
        run_tribe()
    else:
        with ThreadPoolExecutor(max_workers=2) as executor:
            future_mistral = executor.submit(run_mistral)
            future_tribe = executor.submit(run_tribe)
            future_mistral.result()
            future_tribe.result()
    
    # Calculate renamed scores
    skill_fit_score = mistral_result.overall
    
    # TribeV2 Brain Score Akshit: converted to 0-100
    brain_score = (
        tribe_result.authenticity * 0.3 +  # Genuine interest
        tribe_result.clarity * 0.4 +        # Clear thinker
        tribe_result.engagement * 0.3       # Engaged
    )
    
    # Difference between Akshit brain signal and skill fit.
    brain_vs_tech = brain_score - skill_fit_score
    
    # Final score requested: average of Skill Fit and TribeV2 Brain score.
    final_score = (skill_fit_score + brain_score) / 2.0
    
    # Recommendation: select only when both are high.
    if skill_fit_score >= 70 and brain_score >= 70 and final_score >= 70:
        rec = "SELECT"
    elif final_score >= 60 and (skill_fit_score >= 60 or brain_score >= 60):
        rec = "HOLD"
    else:
        rec = "REJECT"

    skill_summary = (
        f"Skill Fit Summary: Degree {mistral_result.degree:.0f}, "
        f"ML {mistral_result.ml_experience:.0f}, "
        f"Intent {mistral_result.personalization:.0f}. "
        f"{mistral_result.overall_reason}"
    )
    brain_summary = (
        f"Brain Summary: authenticity {tribe_result.authenticity:.0f}, "
        f"clarity {tribe_result.clarity:.0f}, engagement {tribe_result.engagement:.0f}, "
        f"prediction {tribe_result.prediction}."
    )
    selection_reason = (
        f"Decision Summary: {rec} because Skill Fit={skill_fit_score:.1f}, "
        f"TribeV2 Brain Score Akshit={brain_score:.1f}, Final={final_score:.1f}."
    )
    
    # Presentable console output (plain, screen-recording friendly).
    print("Scorecard")
    print(f"{'Skill Fit Score':<34}: {skill_fit_score:6.1f}/100")
    print(f"{'  - Degree Fit':<34}: {mistral_result.degree:6.1f}")
    print(f"{'  - ML Experience Fit':<34}: {mistral_result.ml_experience:6.1f}")
    print(f"{'  - Intent/Personalization Fit':<34}: {mistral_result.personalization:6.1f}")
    print(f"{'TribeV2 Brain Score Akshit':<34}: {brain_score:6.1f}/100")
    print(f"{'  - Authenticity':<34}: {tribe_result.authenticity:6.1f}")
    print(f"{'  - Clarity':<34}: {tribe_result.clarity:6.1f}")
    print(f"{'  - Engagement':<34}: {tribe_result.engagement:6.1f}")
    print(f"{'  - Brain Prediction':<34}: {tribe_result.prediction}")
    print(f"{'Brain vs Skill Diff':<34}: {brain_vs_tech:+6.1f} ({'AGREE' if abs(brain_vs_tech) < 10 else 'DISAGREE'})")
    print(f"{'Final Score (avg of both)':<34}: {final_score:6.1f}/100")
    print(f"{'Decision':<34}: {rec}")
    print(skill_summary)
    print(brain_summary)
    print(selection_reason)
    
    return CandidateScore(
        id=candidate_id,
        name=name,
        email=email,
        mistral=mistral_result,
        tribe=tribe_result,
        brain_score=brain_score,
        technical_score=skill_fit_score,
        final_score=final_score,
        brain_vs_tech_diff=brain_vs_tech,
        recommendation=rec,
        timestamp=datetime.now().isoformat()
    )

# ═══════════════════════════════════════════════════════════════════════════
# MAIN WORKFLOW
# ═══════════════════════════════════════════════════════════════════════════

def score_all_candidates():
    """Score all unscored candidates with Mistral + TRIBE."""
    
    tribe_model = load_tribe_model()
    
    conn = get_db()
    c = conn.cursor()
    c.execute('SELECT id, name, email, resume_text, cover_note FROM candidates WHERE final_score = -1 ORDER BY created_at')
    candidates = c.fetchall()
    
    print(f"\nScoring {len(candidates)} candidates with Mistral 7B + TRIBE v2")
    print("TRIBE uses email/cover + extracted resume text (read path only; no audio/video).\n")
    
    total = len(candidates)
    last_idx = 0
    try:
        for idx, row in enumerate(candidates, 1):
            last_idx = idx
            write_live_state({
                "status": "processing",
                "index": idx,
                "total": total,
                "candidate": {
                    "id": row['id'],
                    "name": row['name'],
                    "email": row['email'],
                },
                "updated_at": datetime.now().isoformat()
            })

            result = score_candidate_parallel(
                row['id'], row['name'], row['email'],
                row['resume_text'] or "", row['cover_note'] or "",
                tribe_model
            )
            
            c.execute('''
            UPDATE candidates SET
                mistral_degree = ?,
                mistral_ml = ?,
                mistral_intent = ?,
                mistral_overall = ?,
                mistral_reason = ?,
                
                tribe_authenticity = ?,
                tribe_clarity = ?,
                tribe_engagement = ?,
                tribe_prediction = ?,
                tribe_raw_response = ?,
                
                brain_score = ?,
                technical_score = ?,
                final_score = ?,
                brain_vs_tech_diff = ?,
                recommendation = ?,
                
                scored_at = ?,
                status = 'scored'
            WHERE id = ?
        ''', (
            result.mistral.degree,
            result.mistral.ml_experience,
            result.mistral.personalization,
            result.mistral.overall,
            result.mistral.overall_reason,
            
            result.tribe.authenticity,
            result.tribe.clarity,
            result.tribe.engagement,
            result.tribe.prediction,
            result.tribe.raw_response,
            
            result.brain_score,
            result.technical_score,
            result.final_score,
            result.brain_vs_tech_diff,
            result.recommendation,
            
            datetime.now().isoformat(),
            row['id']
        ))

            conn.commit()

            tribe_raw = result.tribe.raw_response
            brain_map_live = _extract_brain_map_from_raw(tribe_raw)

            write_live_state({
                "status": "scored",
                "index": idx,
                "total": total,
                "candidate": {
                    "id": result.id,
                    "name": result.name,
                    "email": result.email,
                    "skill_fit_score": round(result.technical_score, 2),
                    "skill_breakdown": {
                        "degree_fit": round(result.mistral.degree, 2),
                        "ml_experience_fit": round(result.mistral.ml_experience, 2),
                        "intent_personalization_fit": round(result.mistral.personalization, 2),
                    },
                    "tribev2_brain_score_akshit": round(result.brain_score, 2),
                    "brain_breakdown": {
                        "authenticity": round(result.tribe.authenticity, 2),
                        "clarity": round(result.tribe.clarity, 2),
                        "engagement": round(result.tribe.engagement, 2),
                        "prediction": result.tribe.prediction,
                        "raw_activity": tribe_raw,
                    },
                    "brain_map": brain_map_live,
                    "brain_vs_skill_diff": round(result.brain_vs_tech_diff, 2),
                    "final_score": round(result.final_score, 2),
                    "decision": result.recommendation,
                    "skill_summary": result.mistral.overall_reason,
                },
                "updated_at": datetime.now().isoformat()
            })
    except KeyboardInterrupt:
        print("\nScoring interrupted (Ctrl+C). Progress for completed candidates is saved.")
        write_live_state({
            "status": "interrupted",
            "index": last_idx,
            "total": total,
            "updated_at": datetime.now().isoformat(),
        })
        raise
    finally:
        conn.close()

    print(f"\nFinished scoring {len(candidates)} candidates")
    write_live_state({
        "status": "completed",
        "index": total,
        "total": total,
        "updated_at": datetime.now().isoformat()
    })

def _derive_rejection_reasons(cand: sqlite3.Row) -> List[str]:
    """Generate human-readable rejection reasons from score breakdown."""
    reasons: List[str] = []
    if cand['mistral_degree'] < 55:
        reasons.append(f"Low degree-fit score ({cand['mistral_degree']:.0f}/100)")
    if cand['mistral_ml'] < 55:
        reasons.append(f"Low ML experience score ({cand['mistral_ml']:.0f}/100)")
    if cand['mistral_intent'] < 50:
        reasons.append(f"Low intent/personalization fit ({cand['mistral_intent']:.0f}/100)")
    if cand['tribe_authenticity'] < 55:
        reasons.append(f"Low neural authenticity signal ({cand['tribe_authenticity']:.0f}/100)")
    if cand['tribe_clarity'] < 55:
        reasons.append(f"Low neural clarity signal ({cand['tribe_clarity']:.0f}/100)")
    if cand['tribe_engagement'] < 55:
        reasons.append(f"Low neural engagement signal ({cand['tribe_engagement']:.0f}/100)")
    if cand['technical_score'] < 70 or cand['brain_score'] < 70:
        reasons.append("Selection rule not met: both Skill Fit and TribeV2 Brain Score must be high")
    if cand['brain_vs_tech_diff'] <= -12:
        reasons.append("Akshit brain signal disagrees with skill profile")
    if cand['final_score'] < 60:
        reasons.append(f"Final combined score below threshold ({cand['final_score']:.0f}/100)")
    return reasons or ["Borderline profile compared to stronger candidates"]

def _format_neural_activity(cand: sqlite3.Row) -> str:
    """Format TRIBE-derived activity metrics from stored JSON."""
    raw = cand['tribe_raw_response']
    if not raw:
        return "No TRIBE JSON payload saved."
    try:
        data = json.loads(raw)
        return (
            f"mean_abs={data.get('mean_abs', 'n/a')}, "
            f"std={data.get('std', 'n/a')}, "
            f"peak_abs={data.get('peak_abs', 'n/a')}"
        )
    except Exception:
        return str(raw)[:240]

def show_top_15():
    """Show top 15 candidates with brain vs tech comparison."""
    conn = get_db()
    c = conn.cursor()
    c.execute('''
        SELECT * FROM candidates 
        WHERE final_score >= 0 
        ORDER BY final_score DESC LIMIT 15
    ''')
    
    candidates = c.fetchall()
    
    print("\n" + "=" * 108)
    print("TOP 15 CANDIDATES - SKILL FIT + TRIBEV2 BRAIN SCORE AKSHIT".center(108))
    print("=" * 108)
    
    for rank, cand in enumerate(candidates, 1):
        print(f"\nRank #{rank} | {cand['name']} | {cand['email']}")
        print("-" * 108)
        print(f"{'Skill Fit Score':<38}: {cand['technical_score']:6.1f}/100")
        print(f"{'  - Degree Fit':<38}: {cand['mistral_degree']:6.1f}")
        print(f"{'  - ML Experience Fit':<38}: {cand['mistral_ml']:6.1f}")
        print(f"{'  - Intent/Personalization Fit':<38}: {cand['mistral_intent']:6.1f}")
        print(f"{'TribeV2 Brain Score Akshit':<38}: {cand['brain_score']:6.1f}/100")
        print(f"{'  - Authenticity':<38}: {cand['tribe_authenticity']:6.1f}")
        print(f"{'  - Clarity':<38}: {cand['tribe_clarity']:6.1f}")
        print(f"{'  - Engagement':<38}: {cand['tribe_engagement']:6.1f}")
        print(f"{'  - Brain Prediction':<38}: {cand['tribe_prediction']}")
        print(f"{'Brain vs Skill Diff':<38}: {cand['brain_vs_tech_diff']:+6.1f} ({'AGREE' if abs(cand['brain_vs_tech_diff']) < 10 else 'DISAGREE'})")
        print(f"{'TRIBE cortical metrics':<38}: {_format_neural_activity(cand)}")
        print(f"{'Final Score (avg of both)':<38}: {cand['final_score']:6.1f}/100")
        print(f"{'Decision':<38}: {cand['recommendation']}")
        print(f"Skill Summary: Degree {cand['mistral_degree']:.0f}, ML {cand['mistral_ml']:.0f}, Intent {cand['mistral_intent']:.0f}.")
        print(f"Brain Summary: authenticity {cand['tribe_authenticity']:.0f}, clarity {cand['tribe_clarity']:.0f}, engagement {cand['tribe_engagement']:.0f}, prediction {cand['tribe_prediction']}.")
        if cand['mistral_reason']:
            print(f"Skill Fit Reason: {cand['mistral_reason']}")
        if cand['recommendation'] == "SELECT":
            print("Selection Reason: Selected because both Skill Fit and TribeV2 Brain Score are high.")
        elif cand['recommendation'] == "HOLD":
            print("Selection Reason: Held for review because only one side is strong or final score is mid-range.")
        else:
            print("Selection Reason: Rejected because both high-score condition was not met.")

    # Also show rejected candidates with explicit reasons.
    c.execute('''
        SELECT * FROM candidates
        WHERE recommendation IN ('REJECT', '🔴 SKIP')
        ORDER BY final_score ASC
        LIMIT 15
    ''')
    rejected = c.fetchall()
    if rejected:
        print("\n" + "=" * 108)
        print("REJECTED CANDIDATES - DETAILED REASONS".center(108))
        print("=" * 108)
        for idx, cand in enumerate(rejected, 1):
            print(f"\nReject #{idx} | {cand['name']} | {cand['email']}")
            print(f"Skill Fit={cand['technical_score']:.1f}, TribeV2 Brain Score Akshit={cand['brain_score']:.1f}, Final={cand['final_score']:.1f}")
            print(f"Brain Breakdown: Authenticity={cand['tribe_authenticity']:.1f}, Clarity={cand['tribe_clarity']:.1f}, Engagement={cand['tribe_engagement']:.1f}, Prediction={cand['tribe_prediction']}")
            print(f"TRIBE cortical metrics: {_format_neural_activity(cand)}")
            print("Reasons:")
            for reason in _derive_rejection_reasons(cand):
                print(f" - {reason}")
            if cand['mistral_reason']:
                print(f"Skill Fit Reason: {cand['mistral_reason']}")
            print("Decision Reason: Rejected because both high-score condition for selection was not met.")

def export_to_csv():
    """Export results to CSV."""
    import csv
    
    conn = get_db()
    c = conn.cursor()
    c.execute('SELECT * FROM candidates WHERE final_score >= 0 ORDER BY final_score DESC')
    
    candidates = c.fetchall()
    
    with open('screener_results.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Rank', 'Name', 'Email',
            'Skill Fit Score', 'TribeV2 Brain Score Akshit', 'Final Score',
            'Brain vs Skill Diff', 'TRIBE Authenticity', 'TRIBE Clarity', 'TRIBE Engagement', 'TRIBE Prediction',
            'Recommendation'
        ])
        
        for rank, cand in enumerate(candidates, 1):
            writer.writerow([
                rank, cand['name'], cand['email'],
                f"{cand['technical_score']:.0f}",
                f"{cand['brain_score']:.0f}",
                f"{cand['final_score']:.0f}",
                f"{cand['brain_vs_tech_diff']:+.0f}",
                f"{cand['tribe_authenticity']:.0f}",
                f"{cand['tribe_clarity']:.0f}",
                f"{cand['tribe_engagement']:.0f}",
                cand['tribe_prediction'],
                cand['recommendation']
            ])
    
    print("✅ Exported to screener_results.csv")


def generate_brain_summary():
    """Generate final combined TribeV2 cortical heatmap across all scored candidates."""
    conn = get_db()
    c = conn.cursor()
    c.execute(
        '''
        SELECT name, tribe_raw_response
        FROM candidates
        WHERE final_score >= 0 AND tribe_raw_response IS NOT NULL AND tribe_raw_response != ''
        '''
    )
    rows = c.fetchall()
    conn.close()

    maps = []
    for row in rows:
        raw = row["tribe_raw_response"]
        try:
            payload = json.loads(raw)
            brain_map = payload.get("brain_map")
            if isinstance(brain_map, list) and len(brain_map) > 1000:
                maps.append(np.asarray(brain_map, dtype=float))
        except Exception:
            continue

    if not maps:
        print("No TribeV2 brain_map arrays found in stored results.")
        print("Run --score with TRIBE loading and completing successfully, then run --brain-summary.")
        return

    min_len = min(m.shape[0] for m in maps)
    stacked = np.vstack([m[:min_len] for m in maps])
    mean_map = stacked.mean(axis=0)

    out_dir = Path("brain_summary")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "brain_map_mean.npy", mean_map)
    np.save(out_dir / "brain_map_all.npy", stacked)

    try:
        from nilearn import datasets, plotting
        from nilearn.surface import load_surf_mesh
        import matplotlib.pyplot as plt

        fsavg = datasets.fetch_surf_fsaverage(mesh="fsaverage5")
        coords_l, _faces_l = load_surf_mesh(fsavg.pial_left)
        n_left = coords_l.shape[0]
        left = mean_map[:n_left]
        right = mean_map[n_left:n_left * 2]
        if right.size < n_left:
            right = np.pad(right, (0, n_left - right.size), mode="constant")

        fig = plt.figure(figsize=(14, 6))
        ax1 = fig.add_subplot(1, 2, 1, projection="3d")
        ax2 = fig.add_subplot(1, 2, 2, projection="3d")

        plotting.plot_surf_stat_map(
            fsavg.infl_left, left, hemi="left", view="lateral",
            bg_map=fsavg.sulc_left, cmap="hot", colorbar=False, axes=ax1
        )
        plotting.plot_surf_stat_map(
            fsavg.infl_right, right, hemi="right", view="lateral",
            bg_map=fsavg.sulc_right, cmap="hot", colorbar=False, axes=ax2
        )
        ax1.set_title("Final Combined Brain Heatmap - Left")
        ax2.set_title("Final Combined Brain Heatmap - Right")

        png_path = out_dir / "final_combined_heatmap.png"
        fig.savefig(png_path, dpi=180, bbox_inches="tight")
        plt.show()
        print(f"Saved: {png_path}")
        print(f"Used {len(maps)} candidates in combined heatmap.")
    except Exception as e:
        print(f"Generated combined brain map arrays, but visualization failed: {e}")
        print(f"Saved arrays in: {out_dir}")

# ═══════════════════════════════════════════════════════════════════════════
# BRAIN CALIBRATION (Advanced Testing)
# ═══════════════════════════════════════════════════════════════════════════

def test_brain_accuracy():
    """
    Test: Does TRIBE v2 match YOUR actual hiring decisions?
    
    This requires you to mark who you actually hired/didn't hire,
    then we compare TRIBE's prediction vs your actual decision.
    """
    
    print("\n🧠 TRIBE BRAIN CALIBRATION TEST")
    print("═" * 100)
    print("\nThis tests if TRIBE v2 can predict YOUR hiring decisions.\n")
    
    conn = get_db()
    c = conn.cursor()
    
    # Get candidates with scores
    c.execute('''
        SELECT id, name, email, brain_score, technical_score, tribe_authenticity
        FROM candidates
        WHERE final_score >= 0
        ORDER BY final_score DESC
        LIMIT 15
    ''')
    
    candidates = c.fetchall()
    
    print(f"For your top {len(candidates)} candidates, tell us who you hired:\n")
    
    correct_predictions = 0
    total_predictions = 0
    
    for idx, cand in enumerate(candidates, 1):
        print(f"{idx}. {cand['name']} - Brain Score: {cand['brain_score']:.0f}/100, Auth: {cand['tribe_authenticity']:.0f}/100")
        response = input(f"   Did you hire this person? (y/n/skip): ").strip().lower()
        
        if response == 'skip':
            continue
        
        hired = 1 if response == 'y' else 0
        total_predictions += 1
        
        # Store decision
        c.execute('''
            INSERT OR REPLACE INTO your_decisions (candidate_id, hired, predicted_by_tribe)
            VALUES (?, ?, ?)
        ''', (cand['id'], hired, cand['brain_score']))
        
        # Check if TRIBE predicted correctly
        tribe_would_recommend = cand['brain_score'] >= 70
        if tribe_would_recommend == hired:
            correct_predictions += 1
            print(f"   ✅ TRIBE correctly predicted!")
        else:
            print(f"   ❌ TRIBE was wrong (predicted {'yes' if tribe_would_recommend else 'no'})")
    
    conn.commit()
    
    if total_predictions > 0:
        accuracy = (correct_predictions / total_predictions) * 100
        print(f"\n🧠 TRIBE Accuracy: {accuracy:.1f}% ({correct_predictions}/{total_predictions})")
        print(f"   {'TRIBE matches your brain!' if accuracy >= 70 else 'TRIBE still learning your style...'}")

# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='Ultimate Resume Screener: Mistral 7B + TRIBE v2'
    )
    
    parser.add_argument('--init', action='store_true', help='Initialize database')
    parser.add_argument('--fetch', action='store_true', help='Fetch from Gmail')
    parser.add_argument('--score', action='store_true', help='Score all candidates')
    parser.add_argument('--top-15', action='store_true', help='Show top 15')
    parser.add_argument('--export', action='store_true', help='Export to CSV')
    parser.add_argument('--test-brain', action='store_true', help='Test TRIBE vs your decisions')
    parser.add_argument('--brain-summary', action='store_true', help='Generate final combined 3D brain heatmap')
    parser.add_argument('--reset', action='store_true', help='Reset scores')
    parser.add_argument(
        '--wipe-all',
        action='store_true',
        help='Delete all candidates, decisions, live_state JSON, and tribev2_cache',
    )

    args = parser.parse_args()

    if args.wipe_all:
        init_database()
        conn = get_db()
        c = conn.cursor()
        c.execute('DELETE FROM candidates')
        c.execute('DELETE FROM your_decisions')
        conn.commit()
        conn.close()
        lp = live_state_path()
        if lp.exists():
            lp.unlink()
        root = Path(__file__).resolve().parent
        for p in (root / "tribev2_cache", root / "__pycache__"):
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)
        print('All candidate data and local analysis caches cleared.')
        return

    if args.init:
        init_database()
    elif args.fetch:
        fetch_applications()
    elif args.score:
        score_all_candidates()
    elif args.top_15:
        show_top_15()
    elif args.export:
        export_to_csv()
    elif args.test_brain:
        test_brain_accuracy()
    elif args.brain_summary:
        generate_brain_summary()
    elif args.reset:
        conn = get_db()
        c = conn.cursor()
        c.execute('UPDATE candidates SET final_score = -1, status = "new"')
        conn.commit()
        conn.close()
        print("✅ Scores reset")
    else:
        parser.print_help()

if __name__ == '__main__':
    main()

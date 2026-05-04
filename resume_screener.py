#!/usr/bin/env python3
"""
Resume Screener v1.0
Local ML-powered resume screening with Ollama + Gmail integration + SQLite tracking

Usage:
    python resume_screener.py --auth              # First-time Gmail OAuth setup
    python resume_screener.py --fetch-new         # Fetch new applications from Gmail
    python resume_screener.py --score             # Score all candidates
    python resume_screener.py --top-15            # Show top 15 ranked candidates
    python resume_screener.py --export <format>   # Export to CSV/JSON
    python resume_screener.py --reset-scores      # Reset and re-score
"""

import os
import sys
import json
import sqlite3
import argparse
import base64
import pickle
from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime
from email.mime.text import MIMEText

# Gmail API
try:
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from google.api_core.exceptions import GoogleAPIError
    import google.auth
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError
except ImportError:
    print("❌ Google API libraries not installed. Install with:")
    print("   pip install google-auth-oauthlib google-auth-httplib2 google-api-python-client")
    sys.exit(1)

# Ollama for local LLM
try:
    import requests
except ImportError:
    print("❌ requests library not installed. Install with: pip install requests")
    sys.exit(1)

# PDF extraction
try:
    import PyPDF2
except ImportError:
    print("⚠️  PyPDF2 not installed. Install with: pip install PyPDF2")
    print("   (Optional, but needed for PDF resume extraction)")

# ==============================================================================
# CONFIG
# ==============================================================================

GMAIL_SCOPES = ['https://www.googleapis.com/auth/gmail.readonly']
GMAIL_LABEL = "AI/ML Intern Applications"  # Change to match your label
OLLAMA_MODEL = "mistral"  # or "neural-chat", "llama2", etc.
OLLAMA_ENDPOINT = "http://localhost:11434/api/generate"

DB_PATH = Path("./screener_candidates.db")
CREDS_PATH = Path("./credentials.json")
TOKEN_PATH = Path("./gmail_token.pickle")

# JD Context — edit for your role and company
JD_CONTEXT = """
Position: AI/ML Engineering Intern (example)
Company: Your Company (replace with your name and product focus)
Focus: (e.g. ML platform, data products, applied LLMs)
Key Skills Required:
- Python (strong)
- ML fundamentals (training, evaluation, iteration)
- LLMs (APIs and/or local models)
- Data wrangling (Pandas, SQL)
- Git + software engineering basics
- At least 1 meaningful ML project/internship

Must-Have:
- Currently in 3rd/final year or recent grad (≤1 yr)
- CS/Data Science/related degree
- Graduation timeline that fits your needs
- Production-grade ML mindset
- Ownership mentality

Application Quality:
- High intent = personalized note showing research on your company/product
- Medium intent = mentions your company but generic structure
- Low intent = generic template with name swapped in
"""

# ==============================================================================
# DATABASE SETUP
# ==============================================================================

def init_database():
    """Initialize SQLite database for tracking candidates."""
    conn = sqlite3.connect(DB_PATH)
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
            raw_message TEXT,
            
            -- Scoring (0-100 per category)
            degree_fit_score REAL DEFAULT -1,
            ml_experience_score REAL DEFAULT -1,
            personalization_score REAL DEFAULT -1,
            overall_fit_score REAL DEFAULT -1,
            
            -- Reasoning
            degree_reasoning TEXT,
            experience_reasoning TEXT,
            personalization_reasoning TEXT,
            overall_reasoning TEXT,
            
            -- Metadata
            scored_at TEXT,
            status TEXT DEFAULT 'new',  -- new, scored, shortlisted, rejected
            rank INTEGER,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    conn.commit()
    conn.close()
    print(f"✅ Database initialized at {DB_PATH}")


def get_db_connection():
    """Get database connection."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# ==============================================================================
# GMAIL OAUTH
# ==============================================================================

def setup_gmail_oauth():
    """Setup Gmail OAuth - run once to authenticate."""
    print("🔐 Setting up Gmail OAuth...")
    print("📝 You need credentials.json from Google Cloud Console:")
    print("   1. Go to https://console.cloud.google.com/")
    print("   2. Create a project or select existing")
    print("   3. Enable Gmail API")
    print("   4. Create OAuth 2.0 Client ID (Desktop app)")
    print("   5. Download as JSON, save as ./credentials.json")
    print()
    
    if not CREDS_PATH.exists():
        print(f"❌ {CREDS_PATH} not found!")
        print("   Please download credentials.json from Google Cloud Console first.")
        return False
    
    flow = InstalledAppFlow.from_client_secrets_file(
        CREDS_PATH, GMAIL_SCOPES
    )
    creds = flow.run_local_server(port=0)
    
    # Save token
    with open(TOKEN_PATH, 'wb') as token:
        pickle.dump(creds, token)
    
    print(f"✅ Gmail OAuth token saved to {TOKEN_PATH}")
    return True


def get_gmail_service():
    """Get authenticated Gmail service."""
    creds = None
    
    if TOKEN_PATH.exists():
        with open(TOKEN_PATH, 'rb') as token:
            creds = pickle.load(token)
    
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            print("❌ No valid Gmail credentials. Run with --auth first.")
            return None
    
    return build('gmail', 'v1', credentials=creds)


def get_label_id(service, label_name: str) -> Optional[str]:
    """Get Gmail label ID by name."""
    try:
        results = service.users().labels().list(userId='me').execute()
        labels = results.get('labels', [])
        
        for label in labels:
            if label['name'] == label_name:
                return label['id']
        
        print(f"⚠️  Label '{label_name}' not found. Available labels:")
        for label in labels:
            print(f"   - {label['name']}")
        return None
    except HttpError as e:
        print(f"❌ Error fetching labels: {e}")
        return None


def extract_pdf_text(pdf_data: bytes) -> str:
    """Extract text from PDF."""
    try:
        pdf_reader = PyPDF2.PdfReader(io.BytesIO(pdf_data))
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
        return text
    except Exception as e:
        print(f"⚠️  Error extracting PDF: {e}")
        return "[PDF extraction failed]"


def fetch_gmail_applications(service, limit: int = 200):
    """Fetch applications from Gmail label."""
    print(f"📧 Fetching applications from Gmail label: '{GMAIL_LABEL}'...")
    
    label_id = get_label_id(service, GMAIL_LABEL)
    if not label_id:
        return
    
    try:
        # Fetch message IDs
        results = service.users().messages().list(
            userId='me',
            labelIds=[label_id],
            maxResults=limit
        ).execute()
        
        message_ids = results.get('messages', [])
        print(f"Found {len(message_ids)} applications")
        
        conn = get_db_connection()
        c = conn.cursor()
        
        for idx, msg_info in enumerate(message_ids, 1):
            msg_id = msg_info['id']
            
            # Check if already in DB
            c.execute('SELECT id FROM candidates WHERE gmail_id = ?', (msg_id,))
            if c.fetchone():
                print(f"  [{idx}/{len(message_ids)}] Skipping (already in DB)")
                continue
            
            try:
                # Fetch full message
                message = service.users().messages().get(
                    userId='me',
                    id=msg_id,
                    format='full'
                ).execute()
                
                headers = message['payload']['headers']
                subject = next((h['value'] for h in headers if h['name'] == 'Subject'), 'N/A')
                sender = next((h['value'] for h in headers if h['name'] == 'From'), 'N/A')
                date = next((h['value'] for h in headers if h['name'] == 'Date'), datetime.now().isoformat())
                
                # Extract body
                body = ""
                if 'parts' in message['payload']:
                    for part in message['payload']['parts']:
                        if part['mimeType'] == 'text/plain':
                            if 'data' in part['body']:
                                body = base64.urlsafe_b64decode(part['body']['data']).decode('utf-8')
                            break
                else:
                    if 'data' in message['payload']['body']:
                        body = base64.urlsafe_b64decode(message['payload']['body']['data']).decode('utf-8')
                
                # Extract attachments (resumes)
                resume_text = ""
                if 'parts' in message['payload']:
                    for part in message['payload']['parts']:
                        if 'filename' in part and part['filename']:
                            filename = part['filename'].lower()
                            if filename.endswith('.pdf') or filename.endswith('.docx'):
                                file_data = base64.urlsafe_b64decode(part['body'].get('data', ''))
                                if filename.endswith('.pdf'):
                                    resume_text += extract_pdf_text(file_data) + "\n"
                                # TODO: Add DOCX extraction
                
                # Store in DB
                c.execute('''
                    INSERT INTO candidates 
                    (gmail_id, name, email, subject, application_date, cover_note, raw_message)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (
                    msg_id,
                    sender.split('<')[0].strip() if '<' in sender else sender,
                    sender.split('<')[1].split('>')[0] if '<' in sender else '',
                    subject,
                    date,
                    body,
                    json.dumps(message)  # Store full message for debugging
                ))
                
                if resume_text:
                    c.execute('UPDATE candidates SET resume_text = ? WHERE gmail_id = ?', 
                             (resume_text, msg_id))
                
                print(f"  [{idx}/{len(message_ids)}] ✅ {sender[:50]}")
                
            except HttpError as e:
                print(f"  [{idx}/{len(message_ids)}] ❌ Error: {e}")
        
        conn.commit()
        conn.close()
        print(f"✅ Fetched and stored applications")
        
    except HttpError as e:
        print(f"❌ Gmail error: {e}")


# ==============================================================================
# OLLAMA INTEGRATION
# ==============================================================================

def call_ollama(prompt: str, system_prompt: str = "") -> str:
    """Call local Ollama model."""
    try:
        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        
        response = requests.post(
            OLLAMA_ENDPOINT,
            json={
                "model": OLLAMA_MODEL,
                "prompt": full_prompt,
                "stream": False,
                "temperature": 0.3,  # Lower temp for consistent scoring
            },
            timeout=60
        )
        
        if response.status_code == 200:
            return response.json()['response'].strip()
        else:
            return f"[Ollama error: {response.status_code}]"
    
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to Ollama. Make sure it's running:")
        print("   ollama serve")
        sys.exit(1)
    except Exception as e:
        return f"[Error: {str(e)}]"


# ==============================================================================
# SCORING ENGINE (The Brain)
# ==============================================================================

def score_candidate(candidate: Dict[str, Any]) -> Dict[str, Any]:
    """Score candidate using Ollama - tuned to think like Akshit."""
    
    scores = {
        'degree_fit_score': -1,
        'ml_experience_score': -1,
        'personalization_score': -1,
        'overall_fit_score': -1,
        'degree_reasoning': '',
        'experience_reasoning': '',
        'personalization_reasoning': '',
        'overall_reasoning': ''
    }
    
    resume = candidate['resume_text'] or "[No resume found]"
    cover = candidate['cover_note'] or "[No cover note]"
    
    print(f"\n📊 Scoring: {candidate['name']}")
    
    # ========== DEGREE & GRADUATION FIT ==========
    print("  • Checking degree/graduation...")
    degree_prompt = f"""
{JD_CONTEXT}

RESUME (excerpt):
{resume[:2000]}

Task: Rate if this candidate matches the degree requirement.
Requirements:
- Currently in 3rd/final year OR recent grad (≤1 year out)
- CS, Data Science, or related field
- Graduation: 2026 or later
- NOT: Mechanical Eng, Civil Eng, etc.

Score 0-100 and explain briefly (1 sentence).
Format: SCORE: XX | REASONING: ...
"""
    
    degree_resp = call_ollama(degree_prompt)
    try:
        score_val = int(degree_resp.split('SCORE:')[1].split('|')[0].strip())
        reasoning = degree_resp.split('REASONING:')[1].strip() if 'REASONING:' in degree_resp else degree_resp
        scores['degree_fit_score'] = score_val
        scores['degree_reasoning'] = reasoning
    except:
        scores['degree_fit_score'] = 50  # Default if parsing fails
        scores['degree_reasoning'] = degree_resp[:200]
    
    # ========== ML EXPERIENCE FIT ==========
    print("  • Checking ML experience...")
    exp_prompt = f"""
{JD_CONTEXT}

RESUME (excerpt):
{resume[:2500]}

Task: Rate this candidate's ML experience against job requirements.
Looking for:
- Strong Python (demonstrated projects, not just coursework)
- ML fundamentals (training, evaluation, experimentation)
- Hands-on LLM experience (APIs, prompting, integration)
- Data wrangling (Pandas, SQL)
- At least 1 meaningful ML project or internship

Score 0-100. Explain in 1 sentence.
Format: SCORE: XX | REASONING: ...
"""
    
    exp_resp = call_ollama(exp_prompt)
    try:
        score_val = int(exp_resp.split('SCORE:')[1].split('|')[0].strip())
        reasoning = exp_resp.split('REASONING:')[1].strip() if 'REASONING:' in exp_resp else exp_resp
        scores['ml_experience_score'] = score_val
        scores['experience_reasoning'] = reasoning
    except:
        scores['ml_experience_score'] = 40
        scores['experience_reasoning'] = exp_resp[:200]
    
    # ========== PERSONALIZATION & INTENT ==========
    print("  • Analyzing application intent...")
    intent_prompt = f"""
{JD_CONTEXT}

COVER NOTE / MESSAGE:
{cover[:1500]}

SUBJECT: {candidate['subject']}

Task: Rate how personalized and intent-driven this application is.
High intent (80-100):
- Shows specific research on your company (mentions product, mission, tech)
- References team or specific projects
- Explains why THIS role, not just "I want an internship"
- Personal touch, not template

Medium intent (40-70):
- Mentions your company by name but generic language
- Generic internship motivation
- Copy-paste structure with name swapped

Low intent (0-40):
- Template email, company name pasted
- No research or personalization
- Generic mass-applied feel

Score 0-100. Explain in 1-2 sentences.
Format: SCORE: XX | REASONING: ...
"""
    
    intent_resp = call_ollama(intent_prompt)
    try:
        score_val = int(intent_resp.split('SCORE:')[1].split('|')[0].strip())
        reasoning = intent_resp.split('REASONING:')[1].strip() if 'REASONING:' in intent_resp else intent_resp
        scores['personalization_score'] = score_val
        scores['personalization_reasoning'] = reasoning
    except:
        scores['personalization_score'] = 30
        scores['personalization_reasoning'] = intent_resp[:200]
    
    # ========== OVERALL FIT ==========
    print("  • Computing overall fit...")
    overall_prompt = f"""
You are evaluating AI/ML internship candidates (edit company name in JD_CONTEXT in the script).

SCORES (out of 100):
- Degree/Graduation fit: {scores['degree_fit_score']}
- ML experience: {scores['ml_experience_score']}
- Application intent/personalization: {scores['personalization_score']}

WEIGHTS (% of final score):
- Degree fit: 20% (must-have)
- ML experience: 50% (core skill)
- Personalization: 30% (shows research and real interest)

Calculate weighted overall score (0-100) and decide: shortlist or reject?

REASONING (1-2 sentences max):
Format: OVERALL_SCORE: XX | SHORTLIST: YES/NO | REASON: ...
"""
    
    overall_resp = call_ollama(overall_prompt)
    try:
        score_val = int(overall_resp.split('OVERALL_SCORE:')[1].split('|')[0].strip())
        scores['overall_fit_score'] = score_val
        scores['overall_reasoning'] = overall_resp[:300]
    except:
        # Fallback: weighted average
        scores['overall_fit_score'] = (
            scores['degree_fit_score'] * 0.2 +
            scores['ml_experience_score'] * 0.5 +
            scores['personalization_score'] * 0.3
        )
        scores['overall_reasoning'] = overall_resp[:300]
    
    return scores


def score_all_candidates():
    """Score all unscored candidates."""
    conn = get_db_connection()
    c = conn.cursor()
    
    c.execute('SELECT * FROM candidates WHERE overall_fit_score = -1 ORDER BY created_at')
    candidates = [dict(row) for row in c.fetchall()]
    
    print(f"\n🎯 Scoring {len(candidates)} unscored candidates...\n")
    
    for idx, candidate in enumerate(candidates, 1):
        print(f"\n[{idx}/{len(candidates)}] {candidate['name']} ({candidate['email']})")
        
        scores = score_candidate(candidate)
        
        # Update DB
        c.execute('''
            UPDATE candidates SET
                degree_fit_score = ?,
                ml_experience_score = ?,
                personalization_score = ?,
                overall_fit_score = ?,
                degree_reasoning = ?,
                experience_reasoning = ?,
                personalization_reasoning = ?,
                overall_reasoning = ?,
                scored_at = ?,
                status = 'scored'
            WHERE id = ?
        ''', (
            scores['degree_fit_score'],
            scores['ml_experience_score'],
            scores['personalization_score'],
            scores['overall_fit_score'],
            scores['degree_reasoning'],
            scores['experience_reasoning'],
            scores['personalization_reasoning'],
            scores['overall_reasoning'],
            datetime.now().isoformat(),
            candidate['id']
        ))
        
        conn.commit()
        
        print(f"   Degree: {scores['degree_fit_score']:.0f} | ML: {scores['ml_experience_score']:.0f} | Intent: {scores['personalization_score']:.0f} | Overall: {scores['overall_fit_score']:.0f}")
    
    conn.close()
    print(f"\n✅ Scoring complete")


def get_top_candidates(n: int = 15) -> List[Dict[str, Any]]:
    """Get top N candidates by overall score."""
    conn = get_db_connection()
    c = conn.cursor()
    
    c.execute('''
        SELECT * FROM candidates 
        WHERE overall_fit_score >= 0 
        ORDER BY overall_fit_score DESC, personalization_score DESC
        LIMIT ?
    ''', (n,))
    
    candidates = [dict(row) for row in c.fetchall()]
    conn.close()
    
    return candidates


def display_top_15():
    """Display top 15 candidates with details."""
    candidates = get_top_candidates(15)
    
    print("\n" + "="*100)
    print("TOP 15 CANDIDATES (AI/ML — see JD_CONTEXT in script)".center(100))
    print("="*100)
    
    for rank, candidate in enumerate(candidates, 1):
        print(f"\n🏆 RANK #{rank}")
        print(f"   Name: {candidate['name']}")
        print(f"   Email: {candidate['email']}")
        print(f"   Applied: {candidate['application_date']}")
        print(f"   Subject: {candidate['subject'][:70]}...")
        print(f"\n   📊 SCORES:")
        print(f"      Degree Fit:       {candidate['degree_fit_score']:>6.1f}/100 → {candidate['degree_reasoning']}")
        print(f"      ML Experience:    {candidate['ml_experience_score']:>6.1f}/100 → {candidate['experience_reasoning']}")
        print(f"      Intent/Personal:  {candidate['personalization_score']:>6.1f}/100 → {candidate['personalization_reasoning']}")
        print(f"      OVERALL:          {candidate['overall_fit_score']:>6.1f}/100")
        print(f"\n   💡 {candidate['overall_reasoning']}")
        print(f"   {'─'*96}")


# ==============================================================================
# EXPORT & REPORTING
# ==============================================================================

def export_candidates(format_type: str = 'csv'):
    """Export candidates to CSV or JSON."""
    candidates = get_top_candidates(50)
    
    if format_type == 'csv':
        import csv
        
        output_file = Path("./screener_candidates_ranked.csv")
        with open(output_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'rank', 'name', 'email', 'degree_score', 'ml_score', 'intent_score', 
                'overall_score', 'status', 'applied_date'
            ])
            writer.writeheader()
            
            for rank, cand in enumerate(candidates, 1):
                writer.writerow({
                    'rank': rank,
                    'name': cand['name'],
                    'email': cand['email'],
                    'degree_score': f"{cand['degree_fit_score']:.1f}",
                    'ml_score': f"{cand['ml_experience_score']:.1f}",
                    'intent_score': f"{cand['personalization_score']:.1f}",
                    'overall_score': f"{cand['overall_fit_score']:.1f}",
                    'status': cand['status'],
                    'applied_date': cand['application_date']
                })
        
        print(f"✅ Exported to {output_file}")
    
    elif format_type == 'json':
        output_file = Path("./screener_candidates_ranked.json")
        
        export_data = [
            {
                'rank': rank,
                'name': cand['name'],
                'email': cand['email'],
                'scores': {
                    'degree': cand['degree_fit_score'],
                    'ml_experience': cand['ml_experience_score'],
                    'personalization': cand['personalization_score'],
                    'overall': cand['overall_fit_score']
                },
                'reasoning': {
                    'degree': cand['degree_reasoning'],
                    'experience': cand['experience_reasoning'],
                    'personalization': cand['personalization_reasoning'],
                    'overall': cand['overall_reasoning']
                },
                'applied_date': cand['application_date']
            }
            for rank, cand in enumerate(candidates, 1)
        ]
        
        with open(output_file, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        print(f"✅ Exported to {output_file}")


# ==============================================================================
# CLI
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description='Resume Screener (Ollama + Gmail)')
    parser.add_argument('--auth', action='store_true', help='Setup Gmail OAuth (run once)')
    parser.add_argument('--fetch-new', action='store_true', help='Fetch new applications')
    parser.add_argument('--score', action='store_true', help='Score all candidates')
    parser.add_argument('--top-15', action='store_true', help='Show top 15')
    parser.add_argument('--export', choices=['csv', 'json'], help='Export results')
    parser.add_argument('--reset-scores', action='store_true', help='Reset scores (dangerous)')
    parser.add_argument('--init-db', action='store_true', help='Initialize database')
    
    args = parser.parse_args()
    
    if args.init_db:
        init_database()
    
    elif args.auth:
        setup_gmail_oauth()
    
    elif args.fetch_new:
        service = get_gmail_service()
        if service:
            fetch_gmail_applications(service)
    
    elif args.score:
        score_all_candidates()
    
    elif args.top_15:
        display_top_15()
    
    elif args.export:
        export_candidates(args.export)
    
    elif args.reset_scores:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute('UPDATE candidates SET overall_fit_score = -1, status = "new"')
        conn.commit()
        conn.close()
        print("✅ Scores reset")
    
    else:
        parser.print_help()


if __name__ == '__main__':
    main()

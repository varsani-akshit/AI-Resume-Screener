#!/usr/bin/env python3
"""
Resume Screener - Setup Validator
Checks that all dependencies, services, and configs are ready before you run the screener.
"""

import sys
import subprocess
import requests
from pathlib import Path

def check_python_packages():
    """Check if required Python packages are installed."""
    print("\n📦 Checking Python packages...")
    
    packages = [
        'google.auth',
        'google.oauth2',
        'google.auth.oauthlib',
        'googleapiclient',
        'PyPDF2',
        'requests'
    ]
    
    missing = []
    for pkg in packages:
        try:
            __import__(pkg)
            print(f"  ✅ {pkg}")
        except ImportError:
            print(f"  ❌ {pkg} (missing)")
            missing.append(pkg)
    
    if missing:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print("   Install with: pip install -r requirements.txt")
        return False
    
    return True


def check_ollama():
    """Check if Ollama is running and has mistral model."""
    print("\n🤖 Checking Ollama setup...")
    
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code != 200:
            print(f"  ❌ Ollama not responding (status {response.status_code})")
            return False
        
        print(f"  ✅ Ollama is running")
        
        # Check for mistral
        models = response.json().get('models', [])
        model_names = [m.get('name', '').split(':')[0] for m in models]
        
        if 'mistral' in model_names:
            print(f"  ✅ mistral model available")
        else:
            print(f"  ⚠️  mistral not found")
            print(f"     Available: {', '.join(model_names)}")
            print(f"     Install with: ollama pull mistral")
            return False
        
        return True
    
    except requests.exceptions.ConnectionError:
        print(f"  ❌ Cannot connect to Ollama")
        print(f"     Start it with: ollama serve")
        return False
    except Exception as e:
        print(f"  ❌ Error: {e}")
        return False


def check_gmail_credentials():
    """Check if Gmail OAuth is set up."""
    print("\n🔐 Checking Gmail OAuth...")
    
    creds_file = Path("./credentials.json")
    token_file = Path("./gmail_token.pickle")
    
    if not creds_file.exists():
        print(f"  ❌ credentials.json not found")
        print(f"     Get it from Google Cloud Console:")
        print(f"     https://console.cloud.google.com/apis/credentials")
        return False
    
    print(f"  ✅ credentials.json found")
    
    if token_file.exists():
        print(f"  ✅ Gmail token already set up")
        return True
    else:
        print(f"  ⚠️  Gmail token not yet generated")
        print(f"     Run: python resume_screener.py --auth")
        return False


def check_database():
    """Check if database exists."""
    print("\n💾 Checking database...")
    
    db_file = Path("./screener_candidates.db")
    
    if db_file.exists():
        print(f"  ✅ Database exists")
        return True
    else:
        print(f"  ⚠️  Database not initialized")
        print(f"     Run: python resume_screener.py --init-db")
        return False


def main():
    print("="*60)
    print("RESUME SCREENER - SETUP VALIDATOR".center(60))
    print("="*60)
    
    checks = [
        ("Python packages", check_python_packages),
        ("Ollama service", check_ollama),
        ("Gmail OAuth", check_gmail_credentials),
        ("Database", check_database),
    ]
    
    results = []
    for name, check_fn in checks:
        try:
            result = check_fn()
            results.append((name, result))
        except Exception as e:
            print(f"  ❌ Error: {e}")
            results.append((name, False))
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY".center(60))
    print("="*60)
    
    all_ready = True
    for name, result in results:
        status = "✅ Ready" if result else "❌ Not ready"
        print(f"{name:.<40} {status}")
        if not result:
            all_ready = False
    
    print("="*60)
    
    if all_ready:
        print("\n🚀 You're all set! Start with:")
        print("   python resume_screener.py --fetch-new")
        print("   python resume_screener.py --score")
        print("   python resume_screener.py --top-15")
    else:
        print("\n⚠️  Some setup steps incomplete. See above for details.")
        sys.exit(1)


if __name__ == '__main__':
    main()

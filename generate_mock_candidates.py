#!/usr/bin/env python3
"""
Resume Screener - Mock Data Generator
Creates realistic test candidates in SQLite for testing without Gmail.
Useful for:
- Testing scoring logic before full run
- Developing filtering/ranking
- Testing without Gmail setup
"""

import sqlite3
from pathlib import Path
from datetime import datetime, timedelta
import random

DB_PATH = Path("./screener_candidates.db")

# Sample candidates with varying quality
SAMPLE_CANDIDATES = [
    {
        'name': 'Priya Sharma',
        'email': 'priya@iitd.ac.in',
        'subject': 'AI/ML Intern Application – Priya Sharma',
        'application_date': datetime.now() - timedelta(days=10),
        'cover_note': '''Hi Akshit,

I've been following ExampleCorp's work on on-chain user behavior analytics and I'm genuinely excited about what you're building. Your approach to unifying behavioral data across multiple blockchains reminds me of Mixpanel's cohort analysis, but for Web3 – that's a massive gap.

I'm currently in my 3rd year at IIT Delhi (CS), graduating 2025 (gap year planned for startup), and have spent the last 6 months building a churn prediction model for a DeFi protocol using LLMs to generate natural language explanations of why users were at risk. Built the feature pipelines with Pandas/SQL, experimented with GPT-4 and Gemini APIs for explanation generation, and shipped it into production.

I'm particularly interested in the orchestration systems and attribution models you mentioned. Would love to contribute to building the intelligence layer that makes sense of product behavior.

Let me know if you'd like to chat!

Priya
GitHub: github.com/priya-ml''',
        'resume_text': '''PRIYA SHARMA
Delhi, India | priya@iitd.ac.in | github.com/priya-ml | +91-98765-43210

EDUCATION
Indian Institute of Technology Delhi (IITD)
B.Tech Computer Science | Expected: May 2025 | GPA: 8.7/10
Relevant Coursework: Machine Learning, Deep Learning, Data Structures, Algorithms, Database Systems

EXPERIENCE
DeFi Analytics Startup (Jan 2024 - Present) | ML Engineering Intern
- Built churn prediction model using historical transaction data and on-chain behavior
- Engineered data pipeline (Pandas, SQL) to transform raw blockchain data into features
- Experimented with OpenAI GPT-4 and Gemini APIs for interpretable explanations
- Shipped model to production with monitoring using Prometheus + custom dashboards
- Increased prediction accuracy from 72% to 86% through iterative model tuning

Flipkart (Jun 2023 - Aug 2023) | Data Science Intern
- Analyzed user click patterns using cohort analysis to identify retention drivers
- Built 5+ data pipelines in Python processing 2M+ daily events
- Reduced analysis time from 2 hours to 5 minutes through optimization

PROJECTS
"Behavior to Actions" - DeFi User Engagement (Personal, Sep 2023)
- Fine-tuned LLaMA-2 7B on Web3 user data to generate actionable insights
- Built REST API (FastAPI) serving model with latency <200ms
- Repo: github.com/priya-ml/b2a

SKILLS
Languages: Python, SQL, JavaScript
ML/Data: PyTorch, TensorFlow, Scikit-learn, Pandas, NumPy, XGBoost
Data Tools: BigQuery, PostgreSQL, Airflow
APIs: OpenAI, Gemini, Hugging Face
DevOps: Git, Docker, AWS (basics)

CERTIFICATIONS
- Deep Learning Specialization (Coursera, in progress)
- SQL for Data Analysis (DataCamp)'''
    },
    {
        'name': 'Rahul Patel',
        'email': 'rahul.p@bits-pilani.ac.in',
        'subject': 'AI/ML Intern Application – Rahul Patel',
        'application_date': datetime.now() - timedelta(days=8),
        'cover_note': '''Hi,

I'm applying for the AI/ML internship role at your company. I have strong Python skills and experience with machine learning. I've built some projects and interned at a few startups. I'm excited to work on building production ML systems and would love to be part of your team.

Thanks,
Rahul''',
        'resume_text': '''RAHUL PATEL
Bangalore | rahul.p@bits-pilani.ac.in | github.com/rahul-ml

EDUCATION
BITS Pilani (Hyderabad Campus)
B.E Computer Science | Graduation: May 2025 | GPA: 7.2/10

EXPERIENCE
Data Science Intern (Jun 2023 - Aug 2023) | Metrics Analytics
- Worked on ML projects
- Used Python and pandas
- Built models with scikit-learn

PROJECTS
Iris Classification (Personal)
- Classified iris flowers using logistic regression
- Achieved 95% accuracy

SKILLS
Python, Machine Learning, Data Analysis, SQL'''
    },
    {
        'name': 'Aisha Khan',
        'email': 'aisha.khan@iisc.ac.in',
        'subject': 'Application for AI/ML Internship',
        'application_date': datetime.now() - timedelta(days=6),
        'cover_note': '''Dear Hiring Team,

I am writing to express my strong interest in the AI/ML Engineering Intern position at ExampleCorp. With my background in Computer Science and passion for machine learning, I believe I am well-suited for this role.

During my studies at IISc Bangalore, I have gained hands-on experience with various machine learning techniques and have worked on several projects. I am particularly interested in working with your team on building intelligent systems.

I am a quick learner and am excited about the opportunity to contribute to your organization. I look forward to discussing how I can add value to your team.

Sincerely,
Aisha Khan''',
        'resume_text': '''AISHA KHAN
Bangalore | aisha.khan@iisc.ac.in

EDUCATION
Indian Institute of Science, Bangalore
B.Tech Computer Science | Expected: July 2026

EXPERIENCE
None specified

PROJECTS
Classifying Handwritten Digits using Neural Networks
- Used MNIST dataset
- Achieved 97% test accuracy

SKILLS
Python, TensorFlow, Deep Learning, Statistics'''
    },
    {
        'name': 'Vikram Singh',
        'email': 'vikram.singh@mechanical-engineering.iit.ac.in',
        'subject': 'AI/ML Internship Application - Vikram Singh',
        'application_date': datetime.now() - timedelta(days=5),
        'cover_note': '''Hello,

I want to apply for the AI/ML internship. I am good with Python and have learned some machine learning on Coursera. I think this would be a great opportunity to gain more experience.

Best regards,
Vikram''',
        'resume_text': '''VIKRAM SINGH
Delhi | vikram.singh@iit.ac.in

EDUCATION
IIT Delhi
B.Tech Mechanical Engineering | Expected: May 2024

EXPERIENCE
No prior work experience

PROJECTS
Completed several online courses in machine learning

SKILLS
Python (Beginner), Excel, Basic Data Analysis'''
    },
    {
        'name': 'Zara Desai',
        'email': 'zara.desai@ashoka.edu.in',
        'subject': 'AI/ML Intern Application – Zara Desai (Research-focused)',
        'application_date': datetime.now() - timedelta(days=4),
        'cover_note': '''Hi Akshit,

I discovered ExampleCorp through a research paper on behavioral analytics (the one you cited from Chainalysis - really well done). Your mission to build the "intelligence layer" for habit-forming products is exactly the kind of work I want to be part of.

I'm a 4th year student at Ashoka University (Data Science major, graduating June 2025) and have been deep in the weeds of LLM research and deployment. Last summer, I built an in-context learning system for a blockchain analytics startup that dynamically adjusted prompts based on user behavior patterns - essentially what you're describing with "natural language querying of data."

Currently working on a research project with our faculty on interpretability in predictive models, which I think directly applies to your cohort/segmentation work.

Would love to discuss how to apply these ideas to Web3 user behavior specifically.

– Zara

P.S. I've been playing around with fine-tuning Llama-2 on transaction data. Could be relevant for your attribution models.''',
        'resume_text': '''ZARA DESAI
Mumbai | zara.desai@ashoka.edu.in | github.com/zara-research

EDUCATION
Ashoka University, Delhi
B.A Data Science | Expected: June 2025 | GPA: 9.1/10
Research Focus: LLM applications in finance/crypto

RESEARCH & PROJECTS
"In-Context Learning for Blockchain Analytics" (Summer 2024)
- Built system that adapts prompts based on user query intent
- Integrated with 3 major crypto protocols' data APIs
- Reduced query latency from 5s to 1.2s through caching optimizations
- Tech: Python, LangChain, OpenAI GPT-4, PostgreSQL

"Interpretability in Fraud Detection Models" (Current, Faculty Collaboration)
- Investigating SHAP values and attention mechanisms for model transparency
- Publishing preliminary findings (preprint available)

INTERNSHIP EXPERIENCE
LLM Research Intern (Jun 2024 - Aug 2024) | AI Startup
- Fine-tuned Llama-2 7B and 13B on financial datasets
- Experimented with LoRA and QLoRA for parameter-efficient training
- Achieved 15% perplexity improvement on domain-specific tasks

SKILLS
Languages: Python, SQL, R
ML/LLM: PyTorch, Hugging Face Transformers, LangChain, PEFT
Data: Pandas, Polars, DuckDB, PostgreSQL
APIs: OpenAI, Hugging Face Inference, Anthropic Claude
MLOps: DVC, W&B, Weights & Biases
DevOps: Git, Docker, basic AWS

PUBLICATIONS & TALKS
- "Fine-tuning LLMs for Domain Adaptation" (Unpublished, available on request)
- Speaker at Local ML Meetup: "From Data to Decisions with LLMs"

AWARDS
- Dean's Merit Scholarship (2023, 2024)
- Best Research Project Award (2024)'''
    },
    {
        'name': 'Arjun Kumar',
        'email': 'arjun.k@nit-hamirpur.ac.in',
        'subject': 'AI/ML Engineering Internship Application',
        'application_date': datetime.now() - timedelta(days=3),
        'cover_note': '''Dear Sir/Madam,

Please find my application for the AI/ML Engineering Internship position. I am a final year student from NIT Hamirpur and have completed several projects in machine learning.

I am confident that my skills and dedication will be valuable to your organization.

Thank you for considering my application.

Regards,
Arjun Kumar''',
        'resume_text': '''ARJUN KUMAR
Hamirpur | arjun.k@nit-hamirpur.ac.in

EDUCATION
National Institute of Technology (NIT) Hamirpur
B.Tech Computer Science | Expected: May 2026

PROJECTS
Image Classification using CNN (Sep 2023)
- Classified fashion items using Keras
- Achieved 91% accuracy

SKILLS
Python, TensorFlow, Machine Learning, SQL (Basic)'''
    },
    {
        'name': 'Neha Gupta',
        'email': 'neha.gupta@iiitd.ac.in',
        'subject': 'AI/ML Intern Application – Neha Gupta | LLM + Analytics Focus',
        'application_date': datetime.now() - timedelta(days=2),
        'cover_note': '''Hey Akshit,

Came across ExampleCorp while researching on-chain cohort analysis tools (was comparing against Dune, Nansen, etc.) and got immediately interested in your approach to unifying behavioral data.

I'm in my 3rd year at IIIT Delhi (CS major, graduating 2025) and have been obsessed with LLMs + analytics intersection. Built an attribution system for a DeFi protocol that uses prompt chaining to trace transaction flows across smart contracts - essentially "asking" the blockchain questions about user intent.

Shipped production code with:
- Redis for caching (Upstash for serverless)
- FastAPI microservices
- Real-time event processing with Kafka
- LLM-powered natural language interface (OpenAI API)

I'm particularly drawn to the "orchestration systems" and "conversational data" aspects of your role. Would be excited to work on making sense of complex behavioral data through LLMs.

Happy to discuss implementation details or jump on a call whenever.

Cheers,
Neha''',
        'resume_text': '''NEHA GUPTA
Delhi | neha.gupta@iiitd.ac.in | github.com/neha-analytics

EDUCATION
IIIT Delhi
B.Tech Computer Science | Expected: May 2025 | GPA: 8.9/10

EXPERIENCE
DeFi Protocol (Nov 2023 - Present) | ML/Analytics Engineer
- Designed attribution system using prompt chaining with GPT-4
- Built REST APIs (FastAPI) for querying behavioral data via natural language
- Implemented Redis/Upstash caching reducing query latency by 70%
- Real-time event processing with Kafka, 100k+ events/day
- Production deployment on GCP Cloud Run with zero downtime

Web3 Analytics Startup (Jul 2023 - Oct 2023) | Data Engineering Intern
- Built ETL pipelines for blockchain data ingestion (BigQuery)
- Optimized SQL queries reducing analysis time from 30min to 2min

PROJECTS
"Natural Language Querying of Blockchain Data" (May 2023)
- Built LLM interface to query transaction graphs
- Integrated with 5+ blockchain APIs
- Repo: github.com/neha-analytics/nlq-blockchain

SKILLS
Languages: Python, SQL, JavaScript
ML/LLM: GPT-4, LangChain, Anthropic, Hugging Face
Data: Pandas, Polars, SQL, BigQuery
DevOps: FastAPI, Docker, GCP (Cloud Run, BigQuery), Kafka
Databases: PostgreSQL, Redis, Upstash
Tools: Git, GitHub Actions, Weights & Biases

CERTIFICATIONS
- GCP Professional Data Engineer (Pending)'''
    },
    {
        'name': 'Samyak Dixit',
        'email': 'samyak.dixit@du.ac.in',
        'subject': 'Application for AI/ML Role',
        'application_date': datetime.now() - timedelta(days=1),
        'cover_note': '''I am interested in your internship position. I have completed coursework in AI and ML and believe I have the required skills. I am eager to learn and contribute.

Looking forward to hearing from you.''',
        'resume_text': '''SAMYAK DIXIT
Delhi | samyak.dixit@du.ac.in

EDUCATION
Delhi University (DU)
B.A/B.Sc (Likely B.Sc) | Year 2 of 3

SKILLS
Python, Machine Learning (Coursework)'''
    },
    {
        'name': 'Divya Sharma',
        'email': 'divya.sharma@manipal.edu.in',
        'subject': 'AI/ML Internship Application - Divya Sharma',
        'application_date': datetime.now(),
        'cover_note': '''Hi,

I'm applying for the AI/ML internship at ExampleCorp. I've been learning ML through online courses and have built a few projects. I'm very interested in working on real products and learning from experienced engineers.

Would appreciate the opportunity!

Best,
Divya''',
        'resume_text': '''DIVYA SHARMA
Manipal | divya.sharma@manipal.edu.in | github.com/divya-ml

EDUCATION
Manipal Academy of Higher Education (MAHE)
B.Tech Data Science | Expected: May 2026 | GPA: 7.8/10

EXPERIENCE
No professional experience

PROJECTS
Movie Recommendation System (Jan 2024)
- Built collaborative filtering system
- Used scikit-learn and pandas
- Achieved 80% RMSE on test set

SKILLS
Python, Machine Learning, Data Analysis, SQL, TensorFlow'''
    },
    {
        'name': 'Karan Mehta',
        'email': 'karan.mehta@iit-bombay.ac.in',
        'subject': 'AI/ML Internship - Karan Mehta (Production Systems Focus)',
        'application_date': datetime.now() - timedelta(days=7),
        'cover_note': '''Hi Akshit,

Found ExampleCorp while researching production ML systems for Web3 analytics. Really impressed by your architecture choices - especially the separation of backend-sdk and worker-sdk for handling different workloads. That's exactly the kind of systems thinking I'm passionate about.

I'm finishing 3rd year at IIT Bombay (CS), graduating 2025, and have spent the last year building and shipping production ML systems. Not just notebooks - actual services handling millions of requests.

Last internship: Built feature store for an AI company, serving features to models with <50ms p99 latency. Dealt with real challenges - data consistency, backfilling, monitoring, drift detection.

Currently: Working on a paper about efficient model serving in resource-constrained environments (relevant for your cloud infrastructure).

I'm less interested in "exciting" problems and more interested in building things that actually work at scale. Your role seems like exactly that.

Open to discussing the technical stack and how to approach the internship.

– Karan

(Built this with FastAPI, PostgreSQL, Redis, and Kubernetes)''',
        'resume_text': '''KARAN MEHTA
Mumbai | karan.mehta@iit-bombay.ac.in | github.com/karan-systems

EDUCATION
IIT Bombay
B.Tech Computer Science | Expected: May 2025 | GPA: 8.5/10
Minor: Computational Physics

EXPERIENCE
AI/ML Infrastructure Intern (Jan 2024 - Present) | Series-B AI Startup
- Designed and built feature store serving 50M+ features/day to production models
- Achieved <50ms p99 latency through intelligent caching and prefetching
- Implemented model monitoring and data drift detection pipelines
- Mentored 2 junior engineers on MLOps best practices

Data Engineering Intern (Jun 2023 - Dec 2023) | Analytics Company
- Optimized data pipeline reducing computation time from 4h to 30min
- Processed 2TB+ of daily event data using Spark and BigQuery

PROJECTS
"Efficient Model Serving at Scale" (Current, Research Paper)
- Investigating quantization and distillation techniques for low-latency inference
- Benchmarking on real-world production workloads
- Preprint: Available on request

"Feature Store from Scratch" (Apr 2023)
- Built end-to-end feature store without external frameworks
- Tech: Python, PostgreSQL, Redis, FastAPI
- Repo: github.com/karan-systems/feature-store

SKILLS
Languages: Python, Go, SQL
ML/Systems: PyTorch, TensorFlow, scikit-learn
Data/Big Data: PySpark, BigQuery, Kafka, Airflow
Databases: PostgreSQL, Redis, DynamoDB
DevOps: Docker, Kubernetes, GitHub Actions, GCP/AWS
Papers & Research: Published 1 workshop paper, 1 in preparation

AWARDS
- Best ML Systems Project (IIT Bombay, 2024)
- Dean's List (2023, 2024)'''
    }
]

def generate_mock_candidates():
    """Insert sample candidates into database."""
    
    # Initialize DB first
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    # Create table if needed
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
            
            degree_fit_score REAL DEFAULT -1,
            ml_experience_score REAL DEFAULT -1,
            personalization_score REAL DEFAULT -1,
            overall_fit_score REAL DEFAULT -1,
            
            degree_reasoning TEXT,
            experience_reasoning TEXT,
            personalization_reasoning TEXT,
            overall_reasoning TEXT,
            
            scored_at TEXT,
            status TEXT DEFAULT 'new',
            rank INTEGER,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    conn.commit()
    
    # Insert sample candidates
    for idx, candidate in enumerate(SAMPLE_CANDIDATES, 1):
        gmail_id = f"mock_{idx}_{candidate['name'].replace(' ', '_')}"
        
        try:
            c.execute('''
                INSERT OR IGNORE INTO candidates 
                (gmail_id, name, email, subject, application_date, cover_note, resume_text)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                gmail_id,
                candidate['name'],
                candidate['email'],
                candidate['subject'],
                candidate['application_date'].isoformat(),
                candidate['cover_note'],
                candidate['resume_text']
            ))
            print(f"✅ Added: {candidate['name']}")
        except sqlite3.IntegrityError:
            print(f"⚠️  Skipped: {candidate['name']} (already exists)")
    
    conn.commit()
    conn.close()
    
    print(f"\n✅ Inserted {len(SAMPLE_CANDIDATES)} mock candidates")
    print(f"📊 Database: {DB_PATH}")
    print(f"\nNext step: python resume_screener.py --score")


if __name__ == '__main__':
    import sys
    
    print("="*60)
    print("RESUME SCREENER - MOCK DATA GENERATOR".center(60))
    print("="*60)
    
    # Warn user
    print("\n⚠️  This will insert 10 sample candidates into the database.")
    print("    This is for TESTING ONLY.")
    
    if Path(DB_PATH).exists():
        print(f"\n⚠️  Database already exists: {DB_PATH}")
        response = input("\nContinue? (yes/no): ").strip().lower()
        if response != 'yes':
            print("Cancelled.")
            sys.exit(0)
    
    generate_mock_candidates()

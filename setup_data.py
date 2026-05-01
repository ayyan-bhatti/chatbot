"""
MASTER SETUP SCRIPT
Handles:
1. CSV data (functions_help.csv) - page names, URLs, help content
2. xsubscribe HTML pages (if saved)
3. Adds everything to chroma_db

Run this ONCE to set up everything.
Run again anytime to add new data.
"""

import csv, json, os, re
import chromadb
import ollama
from bs4 import BeautifulSoup

BASE_URL = "https://smf.xsubscribe.com"

# ── Clean HTML to plain text ──────────────────────────
def clean_html(html_text):
    if not html_text or not html_text.strip():
        return ""
    try:
        soup = BeautifulSoup(html_text, "html.parser")
        text = soup.get_text(separator=" ", strip=True)
        # Clean up extra spaces
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    except:
        return html_text.strip()

# ── Connect to database ───────────────────────────────
print("Connecting to database...")
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection("api_docs")
print(f"Current DB size: {collection.count()} chunks")

all_chunks = []

# ══════════════════════════════════════════════════════
# PART 1: Process CSV file
# ══════════════════════════════════════════════════════
CSV_FILE = "functions_help.csv"

if os.path.exists(CSV_FILE):
    print(f"\n[1/2] Processing {CSV_FILE}...")
    
    with open(CSV_FILE, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    print(f"  Found {len(rows)} rows")
    
    for row in rows:
        name     = row.get("name", "").strip()
        context  = row.get("context", "").strip()
        command  = row.get("command", "").strip()
        desc     = row.get("discription", "").strip()
        content  = clean_html(row.get("help_content", ""))
        reseller = clean_html(row.get("help_content_reseller", ""))

        if not name:
            continue

        # Build full URL
        url = BASE_URL + command if command else BASE_URL + "/" + context

        # Build rich text chunk
        chunk_parts = [
            f"PAGE NAME: {name}",
            f"PAGE URL: {url}",
            f"URL PATH: {command}",
            f"CONTEXT: {context}",
        ]
        if desc and desc != name:
            chunk_parts.append(f"DESCRIPTION: {desc}")
        if content:
            chunk_parts.append(f"HELP CONTENT: {content[:800]}")
        if reseller and reseller != content:
            chunk_parts.append(f"RESELLER INFO: {reseller[:400]}")

        chunk_text = "\n".join(chunk_parts)

        if len(chunk_text) > 50:
            all_chunks.append({
                "id": f"csv_{row.get('f_id', name)}",
                "text": chunk_text,
                "meta": {
                    "title": name,
                    "page": context or command.strip("/"),
                    "url": url
                }
            })

    print(f"  Created {len(all_chunks)} chunks from CSV")
else:
    print(f"\n[1/2] {CSV_FILE} not found — skipping")
    print(f"  Copy functions_help.csv to this folder to add it")

# ══════════════════════════════════════════════════════
# PART 2: Process xsubscribe HTML pages
# ══════════════════════════════════════════════════════
print(f"\n[2/2] Processing xsubscribe HTML pages...")

XSUB_PAGES = [
    ("xsub_home.html",         "/",               "Home"),
    ("xsub_ulist.html",        "/ulist",          "User List"),
    ("xsub_msubscribers.html", "/msubscribers",   "Manage Subscribers"),
    ("xsub_login.html",        "/login",          "Login"),
    ("xsub_transactions.html", "/transactions",   "Transactions"),
    ("xsub_resellers.html",    "/resellers",      "Resellers"),
    ("xsub_services.html",     "/services",       "Services"),
    ("xsub_subscribers.html",  "/msubscribers",   "Subscribers"),
]

html_count = 0
for filename, path, title in XSUB_PAGES:
    if not os.path.exists(filename):
        continue

    with open(filename, "r", encoding="utf-8", errors="ignore") as f:
        html = f.read()

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script","style","nav","footer","header","noscript"]):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)
    lines = [l.strip() for l in text.splitlines() if l.strip() and len(l.strip()) > 3]
    text = "\n".join(lines)

    if len(text) < 100:
        # Try getting just visible text differently
        text = soup.get_text(separator=" ", strip=True)
        text = re.sub(r'\s+', ' ', text).strip()

    if len(text) < 30:
        print(f"  SKIP {filename} — too little text ({len(text)} chars)")
        continue

    full_url = BASE_URL + path
    chunk_size, overlap = 500, 80
    i = 0
    while i < len(text):
        chunk = text[i:i+chunk_size].strip()
        if len(chunk) > 40:
            enriched = f"PAGE NAME: {title}\nPAGE URL: {full_url}\nURL PATH: {path}\n\n{chunk}"
            all_chunks.append({
                "id": f"xsub_{path.strip('/') or 'home'}_{i}",
                "text": enriched,
                "meta": {"title": title, "page": path.strip("/") or "home", "url": full_url}
            })
            html_count += 1
        i += chunk_size - overlap

    print(f"  {filename} → {full_url} — OK")

if html_count == 0:
    print("  No xsubscribe HTML files found yet")
    print("  Save pages from browser as xsub_PAGENAME.html to add them")

# ══════════════════════════════════════════════════════
# PART 3: Embed and store everything
# ══════════════════════════════════════════════════════
print(f"\n[3/3] Embedding {len(all_chunks)} total chunks...")

if len(all_chunks) == 0:
    print("Nothing to add!")
    input("Press Enter to exit..."); exit()

# Check Ollama
print("Checking Ollama...")
try:
    ollama.embeddings(model="nomic-embed-text", prompt="test")
    print("Ollama OK!")
except Exception as e:
    print(f"ERROR: Ollama not running — {e}")
    print("Make sure: ollama serve")
    input("Press Enter to exit..."); exit()

added = 0
skipped = 0

for i, item in enumerate(all_chunks):
    chunk_id = item["id"]
    
    # Skip if already in DB
    try:
        existing = collection.get(ids=[chunk_id])
        if existing["ids"]:
            skipped += 1
            continue
    except:
        pass

    try:
        resp = ollama.embeddings(model="nomic-embed-text", prompt=item["text"])
        collection.add(
            documents=[item["text"]],
            embeddings=[resp["embedding"]],
            ids=[chunk_id],
            metadatas=[item["meta"]]
        )
        added += 1
    except Exception as e:
        if "already exists" not in str(e).lower():
            print(f"  Error on chunk {chunk_id}: {e}")

    if (i+1) % 10 == 0 or (i+1) == len(all_chunks):
        print(f"  Progress: {i+1}/{len(all_chunks)} (added:{added} skipped:{skipped})", end="\r")

print(f"\n\nDone!")
print(f"  Added:   {added} new chunks")
print(f"  Skipped: {skipped} already existed")
print(f"  DB total: {collection.count()} chunks")
print("\nRestart server.py to use the updated data.")
input("Press Enter to exit...")

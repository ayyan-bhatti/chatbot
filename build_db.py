import json
import chromadb
import ollama
import os

print("Starting database build...")

# Check docs file exists
if not os.path.exists("docs_sections.json"):
    print("ERROR: docs_sections.json not found! Run scrape.py first.")
    input("Press Enter to exit...")
    exit()

with open("docs_sections.json", "r", encoding="utf-8") as f:
    sections = json.load(f)

print(f"Loaded {len(sections)} sections from docs")

if len(sections) == 0:
    print("ERROR: No sections found! scrape.py did not collect any data.")
    input("Press Enter to exit...")
    exit()

# Check Ollama is running
print("Checking Ollama...")
try:
    test = ollama.embeddings(model="nomic-embed-text", prompt="test")
    print("Ollama OK!")
except Exception as e:
    print(f"ERROR: Ollama not working: {e}")
    print("Make sure ollama is running and nomic-embed-text is pulled")
    print("Run: ollama pull nomic-embed-text")
    input("Press Enter to exit...")
    exit()

# Setup ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")
try:
    client.delete_collection("api_docs")
    print("Cleared old database")
except:
    pass

collection = client.create_collection("api_docs")

# Chunk sections
def chunk_text(text, size=400, overlap=60):
    chunks = []
    i = 0
    while i < len(text):
        chunk = text[i:i+size].strip()
        if chunk:
            chunks.append(chunk)
        i += size - overlap
    return chunks

all_chunks, all_ids, all_metas = [], [], []

for i, section in enumerate(sections):
    chunks = chunk_text(section["content"])
    for j, chunk in enumerate(chunks):
        all_chunks.append(chunk)
        all_ids.append(f"s{i}_c{j}")
        all_metas.append({"title": section["title"], "page": section["page"]})

print(f"Total chunks to embed: {len(all_chunks)}")
print("This will take 5-15 minutes, please wait...\n")

# Embed in batches
batch_size = 5
for i in range(0, len(all_chunks), batch_size):
    batch = all_chunks[i:i+batch_size]
    batch_ids = all_ids[i:i+batch_size]
    batch_metas = all_metas[i:i+batch_size]

    embeddings = []
    for chunk in batch:
        try:
            resp = ollama.embeddings(model="nomic-embed-text", prompt=chunk)
            embeddings.append(resp["embedding"])
        except Exception as e:
            print(f"  Embedding error: {e}")
            continue

    if embeddings:
        collection.add(
            documents=batch[:len(embeddings)],
            embeddings=embeddings,
            ids=batch_ids[:len(embeddings)],
            metadatas=batch_metas[:len(embeddings)]
        )

    done = min(i+batch_size, len(all_chunks))
    print(f"Progress: {done}/{len(all_chunks)} chunks", end="\r")

print(f"\nDONE! Database built with {len(all_chunks)} chunks")
input("Press Enter to exit...")
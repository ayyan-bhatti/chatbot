import json, os, sqlite3, secrets, hashlib, time, re
import chromadb, ollama, httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ── Database setup ────────────────────────────────────
def init_db():
    conn = sqlite3.connect("users.db")
    conn.execute("""CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY, username TEXT UNIQUE, password TEXT, created_at REAL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS sessions (
        token TEXT PRIMARY KEY, username TEXT, created_at REAL)""")
    cur = conn.execute("SELECT COUNT(*) FROM users")
    if cur.fetchone()[0] == 0:
        pw = hashlib.sha256("admin123".encode()).hexdigest()
        conn.execute("INSERT INTO users (username,password,created_at) VALUES (?,?,?)", ("admin",pw,time.time()))
        print("Default user: admin / admin123")
    conn.commit(); conn.close()

init_db()

# ── Load ChromaDB ─────────────────────────────────────
print("Loading database...")
try:
    db_client = chromadb.PersistentClient(path="./chroma_db")
    collection = db_client.get_or_create_collection("api_docs")
    print(f"Database ready — {collection.count()} chunks")
except Exception as e:
    print(f"WARNING: {e}")
    collection = None

# ── Session docs (uploaded files per user) ────────────
session_docs = {}

# ── Helpers ───────────────────────────────────────────
def hash_pw(pw): return hashlib.sha256(pw.encode()).hexdigest()

def verify_token(token):
    conn = sqlite3.connect("users.db")
    row = conn.execute("SELECT username FROM sessions WHERE token=?", (token,)).fetchone()
    conn.close()
    if not row: raise HTTPException(401, "Not logged in")
    return row[0]

# ── Smart: detect if question needs docs ─────────────
SMALL_TALK = [
    "hello","hi","hey","how are you","what's up","sup","good morning",
    "good evening","good night","bye","goodbye","thanks","thank you",
    "who are you","what are you","what can you do","help me","ok","okay",
    "cool","nice","great","awesome","lol","haha","yes","no","sure","yep","nope"
]

DOC_KEYWORDS = [
    "url","page","link","api","function","parameter","endpoint","login",
    "register","user","subscriber","subscription","transaction","credit",
    "password","token","error","code","request","response","how do i",
    "what is the","where is","show me","what does","xsubscribe","subscriptiondna",
    "ulist","msubscribers","/","https"
]

def needs_docs(query: str) -> bool:
    q = query.lower().strip()
    # Very short or pure small talk → no docs needed
    if len(q) < 4: return False
    if any(q == s or q.startswith(s) for s in SMALL_TALK): return False
    if len(q.split()) <= 3 and not any(k in q for k in DOC_KEYWORDS): return False
    # Has doc-related keywords → use docs
    if any(k in q for k in DOC_KEYWORDS): return True
    # Medium length question → use docs
    if len(q.split()) > 5: return True
    return False

def search_docs(query, n=5):
    if collection is None or collection.count() == 0: return [], []
    try:
        resp = ollama.embeddings(model="nomic-embed-text", prompt=query)
        results = collection.query(query_embeddings=[resp["embedding"]], n_results=min(n, collection.count()))
        return results["documents"][0], results["metadatas"][0]
    except Exception as e:
        print(f"Search error: {e}"); return [], []

def search_session(token, query, n=3):
    if token not in session_docs or not session_docs[token]: return []
    words = [w for w in query.lower().split() if len(w) > 2]
    scored = []
    for chunk in session_docs[token]:
        lo = chunk.lower()
        score = sum(lo.count(w) for w in words)
        if score > 0: scored.append((score, chunk))
    scored.sort(reverse=True)
    return [c for _, c in scored[:n]]

DONT_KNOW = ["i don't have that information","not covered","i don't have specific","i do not have"]
def is_dont_know(t): return any(p in t.lower() for p in DONT_KNOW)

# ── Models ────────────────────────────────────────────
class LoginReq(BaseModel):
    username: str; password: str

class ChatReq(BaseModel):
    messages: list
    model: str = "qwen2.5:3b"
    token: str = ""
    openai_key: str = ""

class ChunkReq(BaseModel):
    token: str; chunks: list; filename: str

# ── Auth ──────────────────────────────────────────────
@app.post("/register")
def register(req: LoginReq):
    if len(req.username) < 3: raise HTTPException(400, "Username must be 3+ chars")
    if len(req.password) < 6: raise HTTPException(400, "Password must be 6+ chars")
    try:
        conn = sqlite3.connect("users.db")
        conn.execute("INSERT INTO users (username,password,created_at) VALUES (?,?,?)",
                     (req.username.lower(), hash_pw(req.password), time.time()))
        conn.commit(); conn.close()
        return {"ok": True}
    except sqlite3.IntegrityError:
        raise HTTPException(400, "Username already taken")

@app.post("/login")
def login(req: LoginReq):
    conn = sqlite3.connect("users.db")
    row = conn.execute("SELECT password FROM users WHERE username=?", (req.username.lower(),)).fetchone()
    conn.close()
    if not row or row[0] != hash_pw(req.password):
        raise HTTPException(401, "Wrong username or password")
    token = secrets.token_hex(32)
    conn = sqlite3.connect("users.db")
    conn.execute("INSERT INTO sessions (token,username,created_at) VALUES (?,?,?)",
                 (token, req.username.lower(), time.time()))
    conn.commit(); conn.close()
    return {"ok": True, "token": token, "username": req.username.lower()}

@app.post("/logout")
def logout(token: str):
    conn = sqlite3.connect("users.db")
    conn.execute("DELETE FROM sessions WHERE token=?", (token,))
    conn.commit(); conn.close()
    if token in session_docs: del session_docs[token]
    return {"ok": True}

@app.get("/me")
def me(token: str):
    return {"username": verify_token(token)}

@app.post("/store-chunks")
def store_chunks(req: ChunkReq):
    verify_token(req.token)
    if req.token not in session_docs: session_docs[req.token] = []
    session_docs[req.token].extend(req.chunks)
    return {"ok": True, "total": len(session_docs[req.token])}

@app.post("/clear-chunks")
def clear_chunks(req: dict):
    token = req.get("token","")
    if token in session_docs: session_docs[token] = []
    return {"ok": True}

@app.get("/health")
def health():
    count = collection.count() if collection else 0
    return {"status": "ok", "chunks": count}

# ── Get available CHAT models only ───────────────────
@app.get("/models")
def get_models():
    """Return only chat-capable models, exclude embedding models"""
    try:
        import httpx as hx
        r = hx.get("http://localhost:11434/api/tags", timeout=5)
        if r.status_code == 200:
            all_models = r.json().get("models", [])
            # Filter out embedding-only models
            EXCLUDE = ["nomic-embed", "embed", "bge-", "e5-", "all-minilm"]
            chat_models = [
                m["name"] for m in all_models
                if not any(ex in m["name"].lower() for ex in EXCLUDE)
            ]
            return {"models": chat_models}
    except Exception as e:
        print(f"Models error: {e}")
    return {"models": ["qwen2.5:3b"]}

# ── Chat ──────────────────────────────────────────────
@app.post("/chat")
async def chat(req: ChatReq):
    try: verify_token(req.token)
    except:
        async def unauth():
            yield f"data: {json.dumps({'type':'error','text':'Not logged in'})}\n\n"
        return StreamingResponse(unauth(), media_type="text/event-stream")

    # Get last user message
    user_msg = ""
    for m in reversed(req.messages):
        if m["role"] == "user":
            user_msg = m["content"]; break

    # Smart: only search docs if question actually needs them
    use_docs = needs_docs(user_msg)
    db_chunks, metas = [], []
    session_chunks = []

    if use_docs:
        db_chunks, metas = search_docs(user_msg)
        session_chunks = search_session(req.token, user_msg)

    all_context = session_chunks + db_chunks

    # Build system prompt
    if all_context:
        context = "\n\n---\n\n".join(all_context[:6])
        system = f"""You are a helpful, friendly AI assistant.

When answering questions about the documentation or website, use the context below.
When asked about page URLs, always provide the full URL from the context.
For general conversation (greetings, small talk, general questions), respond naturally and friendly without referencing the documentation.
Be concise and clear.

DOCUMENTATION CONTEXT:
{context}"""
    else:
        # Pure general AI for small talk / general questions
        system = "You are a helpful, friendly AI assistant. Be concise, warm, and natural."

    messages = [{"role": "system", "content": system}]
    messages.extend(req.messages[-8:])

    async def generate():
        full = ""
        try:
            response = ollama.chat(model=req.model, messages=messages, stream=True)
            for chunk in response:
                text = chunk["message"]["content"]
                if text:
                    full += text
                    yield f"data: {json.dumps({'type':'content','text':text})}\n\n"

            # OpenAI fallback only if docs were searched and answer was poor
            if use_docs and is_dont_know(full) and req.openai_key.startswith("sk-"):
                yield f"data: {json.dumps({'type':'openai_start'})}\n\n"
                oai_msgs = [{"role":"system","content":"You are a helpful assistant."}]
                oai_msgs.extend(req.messages[-4:])
                async with httpx.AsyncClient(timeout=30) as c:
                    async with c.stream("POST",
                        "https://api.openai.com/v1/chat/completions",
                        headers={"Authorization":f"Bearer {req.openai_key}","Content-Type":"application/json"},
                        json={"model":"gpt-3.5-turbo","messages":oai_msgs,"stream":True,"max_tokens":500}
                    ) as r:
                        async for line in r.aiter_lines():
                            if line.startswith("data: ") and line != "data: [DONE]":
                                try:
                                    cd = json.loads(line[6:])
                                    content = cd["choices"][0]["delta"].get("content","")
                                    if content:
                                        yield f"data: {json.dumps({'type':'content','text':content,'openai':True})}\n\n"
                                except: pass

            sources = list(set([m.get("url") or m.get("page","") for m in metas[:2]])) if metas else []
            yield f"data: {json.dumps({'type':'done','sources':sources if use_docs else []})}\n\n"

        except Exception as e:
            print(f"Error: {e}")
            yield f"data: {json.dumps({'type':'error','text':str(e)})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")

def serve_ui():
    return FileResponse("chatbot.html")

@app.get("/")
def home():
    return FileResponse("chatbot.html")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)

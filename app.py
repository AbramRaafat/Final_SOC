import asyncio
import hashlib
import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Annotated, List, Optional, Dict, Any, Literal, Tuple

from fastapi import FastAPI, HTTPException, Header, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StringConstraints
from dotenv import load_dotenv

load_dotenv()

from langchain.docstore.document import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_google_genai import ChatGoogleGenerativeAI
import google.generativeai as genai

import faiss


try:
    import groq  
except Exception:
    groq = None

try:
    from huggingface_hub import InferenceClient  
except Exception:
    InferenceClient = None

# --- Config ---

INDEX_DIR = os.getenv("INDEX_DIR", "").strip()
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")

# Defaults; can be overridden per-request
LLM_PROVIDER_DEFAULT = os.getenv("LLM_PROVIDER", "google").lower()
LLM_MODEL_DEFAULT = os.getenv("LLM_MODEL", "gemini-2.0-flash-lite")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))

REQUEST_TIMEOUT_SECONDS = int(os.getenv("REQUEST_TIMEOUT_SECONDS", "20"))
MAX_INPUT_CHARS = int(os.getenv("MAX_INPUT_CHARS", "5000"))

SOC_API_KEY = os.getenv("SOC_API_KEY", "")
ROLE = os.getenv("ROLE", "analyst")

ALLOWED_INDEX_BASE_DIR = Path(os.getenv("ALLOWED_INDEX_BASE_DIR", "indexes")).resolve()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
HF_TOKEN = os.getenv("HF_TOKEN", "")

# --- Type aliases for Pylance ---

BoundedStr = Annotated[str, StringConstraints(min_length=1, max_length=MAX_INPUT_CHARS)]

# --- Lazy singletons / caches ---

_llm_cache: Dict[Tuple[str, str, float], Any] = {}
_retriever = None

# --- Security / Auth ---

def require_api_key(x_api_key: Optional[str] = Header(None)) -> None:
    if not SOC_API_KEY:
        # Fail fast if misconfigured
        raise HTTPException(status_code=500, detail="Server misconfigured: SOC_API_KEY not set")
    if x_api_key != SOC_API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")


def redacted(value: str) -> str:
    if not value:
        return value
    if len(value) <= 6:
        return "***"
    return value[:3] + "..." + value[-3:]

# --- Observability / Middleware ---

app = FastAPI(title="AI SOC Copilot (Hardened MVP)")

@app.middleware("http")
async def logging_middleware(request: Request, call_next):
    try:
        body = b""
        if request.method in ("POST", "PUT", "PATCH"):
            body = await request.body()
        # Redact obvious secrets
        safe_body = body.decode("utf-8", errors="ignore")
        safe_body = safe_body.replace(SOC_API_KEY, "***") if SOC_API_KEY else safe_body
        response = await call_next(request)
        return response
    except Exception as e:
        return JSONResponse(status_code=500, content={"detail": f"Unhandled error: {str(e)}"})

# --- Safe vectorstore loader ---

def verify_manifest(dir_path: Path) -> Dict[str, Any]:
    manifest_path = dir_path / "manifest.json"
    if not manifest_path.exists():
        raise RuntimeError(f"manifest.json missing under {dir_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for fname, meta in manifest.get("files", {}).items():
        fpath = dir_path / fname
        if not fpath.exists():
            raise RuntimeError(f"{fname} missing under {dir_path}")
        want = meta.get("sha256")
        have = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if want and have != want:
            raise RuntimeError(f"Checksum mismatch for {fname}")
    return manifest


def load_safe_vectorstore(index_dir: str, embeddings: HuggingFaceEmbeddings) -> FAISS:
    # Enforce base dir whitelist
    dir_path = Path(index_dir).resolve()
    if ALLOWED_INDEX_BASE_DIR not in dir_path.parents and ALLOWED_INDEX_BASE_DIR != dir_path:
        raise RuntimeError("INDEX_DIR not under ALLOWED_INDEX_BASE_DIR")

    _ = verify_manifest(dir_path)

    index = faiss.read_index(str(dir_path / "index.faiss"))
    with (dir_path / "index_to_docstore_id.json").open("r", encoding="utf-8") as f:
        index_to_docstore_id = {int(k): v for k, v in json.load(f).items()}

    docs_dict: Dict[str, Document] = {}
    with (dir_path / "docs.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            docs_dict[rec["id"]] = Document(page_content=rec["page_content"], metadata=rec["metadata"])

    from langchain.docstore.in_memory import InMemoryDocstore
    docstore = InMemoryDocstore(docs_dict)

    vs = FAISS(
        embedding_function=embeddings,
        index=index,
        docstore=docstore,
        index_to_docstore_id=index_to_docstore_id
    )
    return vs


def get_retriever():
    global _retriever
    if _retriever is not None:
        return _retriever
    if not INDEX_DIR:
        raise RuntimeError("INDEX_DIR not set; see .env.example")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True}
    )

    try:
        vs = load_safe_vectorstore(INDEX_DIR, embeddings)
    except Exception as e:
        raise RuntimeError(f"Failed to load safe FAISS index at {INDEX_DIR}: {e}")

    _retriever = vs.as_retriever(search_type="similarity", search_kwargs={"k": 4})
    return _retriever


async def ainvoke_with_timeout(llm, prompt: str):
    return await asyncio.wait_for(llm.ainvoke(prompt), timeout=REQUEST_TIMEOUT_SECONDS)


# --- Provider adapters ---

class _SimpleResp:
    def __init__(self, content: str):
        self.content = content


class _GroqAdapter:
    def __init__(self, model: str, temperature: float, api_key: str):
        if groq is None:
            raise RuntimeError("groq SDK not installed; add 'groq' to requirements")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY not set")
        self.client = groq.Groq(api_key=api_key)
        self.model = model
        self.temperature = temperature

    async def ainvoke(self, prompt: str):
        def _call():
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a SOC copilot."},
                    {"role": "user", "content": prompt},
                ],
                temperature=self.temperature,
            )
            return resp
        resp = await asyncio.to_thread(_call)
        text = resp.choices[0].message.content if resp and resp.choices else ""
        return _SimpleResp(text)


class _HFAdapter:
    def __init__(self, model: str, temperature: float, token: str):
        if InferenceClient is None:
            raise RuntimeError("huggingface_hub not installed; add 'huggingface_hub' to requirements")
        if not token:
            raise RuntimeError("HF_TOKEN not set")
        self.client = InferenceClient(token=token)
        self.model = model
        # HF API can be picky about 0.0 temperature, so we set a tiny floor
        self.temperature = temperature if temperature > 0.01 else 0.01

    async def ainvoke(self, prompt: str):
        def _call():
            # *** FIX: Use chat_completion for Instruct/Chat models ***
            messages = [
                {"role": "system", "content": "You are a SOC copilot."},
                {"role": "user", "content": prompt},
            ]
            
            resp = self.client.chat_completion(
                messages=messages,
                model=self.model,
                max_tokens=512,  # Note: chat_completion uses max_tokens
                temperature=self.temperature,
                stream=False,
            )
            # Extract the response text
            return resp.choices[0].message.content if resp and resp.choices else ""

        text = await asyncio.to_thread(_call)
        return _SimpleResp(text)


def get_llm(provider: Optional[str] = None, model: Optional[str] = None, temperature: Optional[float] = None):
    prov = (provider or LLM_PROVIDER_DEFAULT).lower()
    mdl = model or LLM_MODEL_DEFAULT
    temp = LLM_TEMPERATURE if temperature is None else float(temperature)

    cache_key = (prov, mdl, temp)
    if cache_key in _llm_cache:
        return _llm_cache[cache_key]

    if prov == "google":
        if not GOOGLE_API_KEY:
            raise RuntimeError("GOOGLE_API_KEY not set")
        genai.configure(api_key=GOOGLE_API_KEY)  # configure once
        llm = ChatGoogleGenerativeAI(model=mdl, temperature=temp)
    elif prov == "groq":
        llm = _GroqAdapter(model=mdl, temperature=temp, api_key=GROQ_API_KEY)
    elif prov in ("hf", "huggingface"):
        llm = _HFAdapter(model=mdl, temperature=temp, token=HF_TOKEN)
    else:
        raise RuntimeError(f"Unknown LLM provider: {prov}")

    _llm_cache[cache_key] = llm
    return llm

# --- Schemas ---

class AskRequest(BaseModel):
    question: BoundedStr
    provider: Optional[str] = None
    model: Optional[str] = None

class AskResponse(BaseModel):
    answer: str
    top_context: List[Dict[str, Any]]

class MapRequest(BaseModel):
    evidence: BoundedStr

class TechniqueHit(BaseModel):
    technique_id: Optional[str]
    name: Optional[str]
    score_hint: Optional[float] = None
    snippet: Optional[str] = None

class MapResponse(BaseModel):
    techniques: List[TechniqueHit]
    top_context: List[Dict[str, Any]]

class SuggestQueryRequest(BaseModel):
    log_excerpt: BoundedStr
    siem: Literal["kql", "spl"] = "kql"
    provider: Optional[str] = None
    model: Optional[str] = None

class SuggestQueryResponse(BaseModel):
    queries: List[str]

# Logs ingestion/search
class LogRecord(BaseModel):
    timestamp: Optional[str] = None
    source: Optional[str] = None
    raw: BoundedStr

class IngestLogsRequest(BaseModel):
    events: List[LogRecord]

class SearchLogsRequest(BaseModel):
    q: Optional[str] = ""
    limit: int = Field(20, ge=1, le=500)

# Feature mode request
class ModeRequest(BaseModel):
    input: BoundedStr
    provider: Optional[str] = None
    model: Optional[str] = None

# --- Helpers ---

TECH_RE = re.compile(r"\bT\d{4}(?:\.\d{3})?\b", re.IGNORECASE)

def docs_to_context(docs: List[Any]) -> List[Dict[str, Any]]:
    ctx = []
    for d in docs:
        ctx.append({
            "name": d.metadata.get("name"),
            "type": d.metadata.get("type"),
            "domain": d.metadata.get("domain"),
            "external_ids": d.metadata.get("external_ids"),
            "tactics": d.metadata.get("tactics"),
            "platforms": d.metadata.get("platforms"),
            "id": d.metadata.get("id"),
            "content_preview": d.page_content[:400]
        })
    return ctx

def siem_style(s: str) -> str:
    return "KQL" if s.lower() == "kql" else "SPL"

# --- Health ---

@app.get("/health")
def health():
    base = str(ALLOWED_INDEX_BASE_DIR)
    return {
        "status": "ok",
        "default_provider": LLM_PROVIDER_DEFAULT,
        "llm_model_default": LLM_MODEL_DEFAULT,
        "embed_model": EMBED_MODEL,
        "index_dir": INDEX_DIR,
        "allowed_base": base
    }

# --- Logs (SQLite) ---

DB_PATH = Path("data/logs.db")
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT,
  source TEXT,
  raw TEXT
)
""")
    conn.commit()
    conn.close()

init_db()

@app.post("/logs/ingest", dependencies=[Depends(require_api_key)])
def ingest_logs(req: IngestLogsRequest):
    conn = sqlite3.connect(DB_PATH)
    with conn:
        for e in req.events:
            conn.execute(
                "INSERT INTO events (ts, source, raw) VALUES (?, ?, ?)",
                (e.timestamp, e.source, e.raw)
            )
    conn.close()
    return {"ingested": len(req.events)}

@app.post("/logs/search", dependencies=[Depends(require_api_key)])
def search_logs(req: SearchLogsRequest):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    if req.q:
        cur.execute(
            "SELECT ts, source, raw FROM events WHERE raw LIKE ? ORDER BY id DESC LIMIT ?",
            (f"%{req.q}%", req.limit)
        )
    else:
        cur.execute(
            "SELECT ts, source, raw FROM events ORDER BY id DESC LIMIT ?",
            (req.limit,)
        )
    rows = [{"timestamp": r[0], "source": r[1], "raw": r[2]} for r in cur.fetchall()]
    conn.close()
    return {"events": rows}

# --- Endpoints (secured) ---

@app.post("/ask", response_model=AskResponse, dependencies=[Depends(require_api_key)])
async def ask(req: AskRequest):
    try:
        retriever = get_retriever()
        llm = get_llm(provider=req.provider, model=req.model)

        docs = retriever.get_relevant_documents(req.question)
        context_text = "\n\n".join(d.page_content for d in docs)

        prompt = f"""Act as a SOC copilot using MITRE ATT&CK context.
Use the provided context to answer the question concisely.
Cite technique IDs and names inline when relevant.

Context:
{context_text}

Question:
{req.question}

Answer:"""

        resp = await ainvoke_with_timeout(llm, prompt)

        return AskResponse(
            answer=getattr(resp, "content", str(resp)),
            top_context=docs_to_context(docs)
        )

    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="LLM request timed out")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/map_to_mitre", response_model=MapResponse, dependencies=[Depends(require_api_key)])
def map_to_mitre(req: MapRequest):
    try:
        retriever = get_retriever()
        docs = retriever.get_relevant_documents(req.evidence)

        techniques: List[TechniqueHit] = []
        for d in docs:
            ext_ids = d.metadata.get("external_ids") or []
            tech_id = next((x for x in ext_ids if str(x).upper().startswith("T")), None)
            techniques.append(TechniqueHit(
                technique_id=tech_id,
                name=d.metadata.get("name"),
                snippet=d.page_content[:280]
            ))

        uniq: Dict[str, TechniqueHit] = {}
        for t in techniques:
            key = t.technique_id or t.name or (t.snippet or "")[:40]
            if key not in uniq:
                uniq[key] = t

        return MapResponse(techniques=list(uniq.values())[:5], top_context=docs_to_context(docs))

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/suggest_queries", response_model=SuggestQueryResponse, dependencies=[Depends(require_api_key)])
async def suggest_queries(req: SuggestQueryRequest):
    try:
        llm = get_llm(provider=req.provider, model=req.model)
        style = siem_style(req.siem)

        prompt = f"""Given this log excerpt, propose three {style} queries for triage and hunting.
Return only queries as bullet lines without commentary.

Log excerpt:
{req.log_excerpt}

Queries:"""

        resp = await ainvoke_with_timeout(llm, prompt)
        text = getattr(resp, "content", str(resp))
        lines = [l.strip("•- ") for l in text.splitlines() if l.strip()]
        return SuggestQueryResponse(queries=lines[:3] if lines else [text])

    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="LLM request timed out")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --- Feature family endpoints (minimal viable prompts) ---

async def generic_mode_handler(mode: str, user_input: str, provider: Optional[str], model: Optional[str]) -> str:
    retriever = get_retriever()
    llm = get_llm(provider=provider, model=model)
    docs = retriever.get_relevant_documents(user_input)
    ctx = "\n\n".join(d.page_content for d in docs[:6])

    prompt = f"""Mode: {mode}
You are a SOC copilot. Use the context to produce a concise, actionable response.
If relevant, cite MITRE technique IDs and names inline.

Context:
{ctx}

Input:
{user_input}

Response:"""
    resp = await ainvoke_with_timeout(llm, prompt)
    return getattr(resp, "content", str(resp))

@app.post("/compliance", dependencies=[Depends(require_api_key)])
async def compliance(req: ModeRequest):
    return {"mode": "compliance", "result": await generic_mode_handler("compliance", req.input, req.provider, req.model)}

@app.post("/forensics", dependencies=[Depends(require_api_key)])
async def forensics(req: ModeRequest):
    return {"mode": "forensics", "result": await generic_mode_handler("forensics", req.input, req.provider, req.model)}

@app.post("/ioc", dependencies=[Depends(require_api_key)])
async def ioc(req: ModeRequest):
    return {"mode": "ioc", "result": await generic_mode_handler("ioc", req.input, req.provider, req.model)}

@app.post("/malware", dependencies=[Depends(require_api_key)])
async def malware(req: ModeRequest):
    return {"mode": "malware", "result": await generic_mode_handler("malware", req.input, req.provider, req.model)}

@app.post("/patch", dependencies=[Depends(require_api_key)])
async def patch(req: ModeRequest):
    return {"mode": "patch", "result": await generic_mode_handler("patch", req.input, req.provider, req.model)}

@app.post("/phishing", dependencies=[Depends(require_api_key)])
async def phishing(req: ModeRequest):
    return {"mode": "phishing", "result": await generic_mode_handler("phishing", req.input, req.provider, req.model)}

@app.post("/risk", dependencies=[Depends(require_api_key)])
async def risk(req: ModeRequest):
    return {"mode": "risk", "result": await generic_mode_handler("risk", req.input, req.provider, req.model)}

@app.post("/threat_actor", dependencies=[Depends(require_api_key)])
async def threat_actor(req: ModeRequest):
    return {"mode": "threat_actor", "result": await generic_mode_handler("threat_actor", req.input, req.provider, req.model)}

@app.post("/vulnerability", dependencies=[Depends(require_api_key)])
async def vulnerability(req: ModeRequest):
    return {"mode": "vulnerability", "result": await generic_mode_handler("vulnerability", req.input, req.provider, req.model)}

@app.post("/yara", dependencies=[Depends(require_api_key)])
async def yara(req: ModeRequest):
    return {"mode": "yara", "result": await generic_mode_handler("yara", req.input, req.provider, req.model)}

@app.get("/")
def root():
    return {
        "status": "ok",
        "endpoints": ["/health", "/ask", "/map_to_mitre", "/suggest_queries",
                      "/logs/ingest", "/logs/search",
                      "/compliance","/forensics","/ioc","/malware","/patch","/phishing",
                      "/risk","/threat_actor","/vulnerability","/yara"]
    }

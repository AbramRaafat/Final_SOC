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

# --- IMPORTS FOR HYBRID SEARCH ---
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
# -------------------------------------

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

LLM_PROVIDER_DEFAULT = os.getenv("LLM_PROVIDER", "google").lower()
LLM_MODEL_DEFAULT = os.getenv("LLM_MODEL", "gemini-2.0-flash-lite")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))

REQUEST_TIMEOUT_SECONDS = int(os.getenv("REQUEST_TIMEOUT_SECONDS", "30"))
MAX_INPUT_CHARS = int(os.getenv("MAX_INPUT_CHARS", "5000"))

SOC_API_KEY = os.getenv("SOC_API_KEY", "")
ROLE = os.getenv("ROLE", "analyst")

ALLOWED_INDEX_BASE_DIR = Path(os.getenv("ALLOWED_INDEX_BASE_DIR", "indexes")).resolve()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
HF_TOKEN = os.getenv("HF_TOKEN", "")

BoundedStr = Annotated[str, StringConstraints(min_length=1, max_length=MAX_INPUT_CHARS)]

_llm_cache: Dict[Tuple[str, str, float], Any] = {}
_retriever_ensemble = None
_retriever_bm25 = None
_retriever_faiss = None

# --- Security / Auth ---

def require_api_key(x_api_key: Optional[str] = Header(None)) -> None:
    if not SOC_API_KEY:
        raise HTTPException(status_code=500, detail="Server misconfigured: SOC_API_KEY not set")
    if x_api_key != SOC_API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")

# --- Observability / Middleware ---

app = FastAPI(title="AI SOC Copilot (Hardened MVP)")

@app.middleware("http")
async def logging_middleware(request: Request, call_next):
    try:
        response = await call_next(request)
        return response
    except Exception as e:
        return JSONResponse(status_code=500, content={"detail": f"Unhandled error: {str(e)}"})

# --- Safe vectorstore loader ---

def verify_manifest(dir_path: Path) -> Dict[str, Any]:
    manifest_path = dir_path / "manifest.json"
    if not manifest_path.exists():
        raise RuntimeError(f"manifest.json missing under {dir_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))

def load_safe_vectorstore(index_dir: str, embeddings: HuggingFaceEmbeddings) -> FAISS:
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

# --- RETRIEVER INITIALIZATION ---

def init_retrievers():
    """Initializes BM25 and FAISS retrievers globally."""
    global _retriever_ensemble, _retriever_bm25, _retriever_faiss
    
    if _retriever_ensemble is not None:
        return _retriever_ensemble, _retriever_bm25, _retriever_faiss

    if not INDEX_DIR:
        raise RuntimeError("INDEX_DIR not set; see .env.example")

    print(f"Loading embeddings: {EMBED_MODEL}...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True}
    )

    try:
        vs = load_safe_vectorstore(INDEX_DIR, embeddings)
    except Exception as e:
        raise RuntimeError(f"Failed to load safe FAISS index at {INDEX_DIR}: {e}")

    # 1. Dense Retriever (FAISS)
    _retriever_faiss = vs.as_retriever(search_type="similarity", search_kwargs={"k": 10})

    # 2. Sparse Retriever (BM25)
    print("Building BM25 Index for Hybrid Search...")
    all_docs = list(vs.docstore._dict.values())
    
    # We use a smarter tokenizer for BM25 to split on punctuation
    def smart_tokenizer(text: str) -> List[str]:
        # Split on whitespace AND punctuation to ensure "Bushwalk," becomes "Bushwalk"
        return re.findall(r'\b\w+\b', text.lower())

    _retriever_bm25 = BM25Retriever.from_documents(all_docs, preprocess_func=smart_tokenizer)
    _retriever_bm25.k = 10

    # 3. Ensemble (Default Equal Weights)
    print("Initializing Ensemble Retriever...")
    _retriever_ensemble = EnsembleRetriever(
        retrievers=[_retriever_bm25, _retriever_faiss],
        weights=[0.5, 0.5]
    )

    return _retriever_ensemble, _retriever_bm25, _retriever_faiss

async def ainvoke_with_timeout(llm, prompt: str):
    return await asyncio.wait_for(llm.ainvoke(prompt), timeout=REQUEST_TIMEOUT_SECONDS)

# --- KEYWORD EXTRACTION (The "Secret Sauce") ---

async def extract_keywords(text: str, llm) -> str:
    """Uses the LLM to turn a messy log into a clean keyword list for BM25."""
    prompt = f"""Extract the most specific technical terms from the text below.
Focus on: Malware Names, Threat Actor Groups, Tool Names, CVE IDs, Registry Keys, File Paths.
Ignore generic words like "web", "shell", "file", "system".
Return ONLY a space-separated list of keywords.

Text:
{text}

Keywords:"""
    
    try:
        # Quick call with short timeout
        resp = await asyncio.wait_for(llm.ainvoke(prompt), timeout=5)
        keywords = getattr(resp, "content", str(resp)).strip()
        # Cleanup: remove newlines, keep it simple
        return keywords.replace("\n", " ")
    except Exception:
        # Fallback: use the original text if extraction fails
        return text

# --- Provider adapters (Standard) ---
class _SimpleResp:
    def __init__(self, content: str): self.content = content

class _GroqAdapter:
    def __init__(self, model: str, temperature: float, api_key: str):
        self.client = groq.Groq(api_key=api_key)
        self.model = model
        self.temperature = temperature
    async def ainvoke(self, prompt: str):
        def _call():
            return self.client.chat.completions.create(model=self.model, messages=[{"role": "user", "content": prompt}], temperature=self.temperature)
        resp = await asyncio.to_thread(_call)
        return _SimpleResp(resp.choices[0].message.content)

class _HFAdapter:
    def __init__(self, model: str, temperature: float, token: str):
        self.client = InferenceClient(token=token)
        self.model = model
        self.temperature = temperature
    async def ainvoke(self, prompt: str):
        def _call():
            return self.client.chat_completion(messages=[{"role": "user", "content": prompt}], model=self.model, max_tokens=512, temperature=self.temperature)
        resp = await asyncio.to_thread(_call)
        return _SimpleResp(resp.choices[0].message.content)

def get_llm(provider: Optional[str] = None, model: Optional[str] = None, temperature: Optional[float] = None):
    prov = (provider or LLM_PROVIDER_DEFAULT).lower()
    mdl = model or LLM_MODEL_DEFAULT
    temp = LLM_TEMPERATURE if temperature is None else float(temperature)
    cache_key = (prov, mdl, temp)
    if cache_key in _llm_cache: return _llm_cache[cache_key]

    if prov == "google":
        genai.configure(api_key=GOOGLE_API_KEY)
        llm = ChatGoogleGenerativeAI(model=mdl, temperature=temp)
    elif prov == "groq":
        llm = _GroqAdapter(model=mdl, temperature=temp, api_key=GROQ_API_KEY)
    elif prov in ("hf", "huggingface"):
        llm = _HFAdapter(model=mdl, temperature=temp, token=HF_TOKEN)
    else:
        raise RuntimeError(f"Unknown provider: {prov}")
    _llm_cache[cache_key] = llm
    return llm

# --- Schemas ---
class AskRequest(BaseModel): question: BoundedStr; provider: Optional[str] = None; model: Optional[str] = None
class AskResponse(BaseModel): answer: str; top_context: List[Dict[str, Any]]
class MapRequest(BaseModel): evidence: BoundedStr
class TechniqueHit(BaseModel): technique_id: Optional[str]; name: Optional[str]; snippet: Optional[str] = None
class MapResponse(BaseModel): techniques: List[TechniqueHit]; top_context: List[Dict[str, Any]]
class SuggestQueryRequest(BaseModel): log_excerpt: BoundedStr; siem: Literal["kql", "spl"] = "kql"; provider: Optional[str] = None; model: Optional[str] = None
class SuggestQueryResponse(BaseModel): queries: List[str]
class LogRecord(BaseModel): timestamp: Optional[str] = None; source: Optional[str] = None; raw: BoundedStr
class IngestLogsRequest(BaseModel): events: List[LogRecord]
class SearchLogsRequest(BaseModel): q: Optional[str] = ""; limit: int = 20
class ModeRequest(BaseModel): input: BoundedStr; provider: Optional[str] = None; model: Optional[str] = None

# --- Helpers ---
def docs_to_context(docs: List[Any]) -> List[Dict[str, Any]]:
    ctx = []
    for d in docs:
        ctx.append({
            "name": d.metadata.get("name"),
            "external_ids": d.metadata.get("external_ids"),
            "tactics": d.metadata.get("tactics"),
            "id": d.metadata.get("id"),
            "content_preview": d.page_content[:400]
        })
    return ctx

def siem_style(s: str) -> str: return "KQL" if s.lower() == "kql" else "SPL"

# --- Endpoints ---
@app.get("/health")
def health(): return {"status": "ok", "embed_model": EMBED_MODEL, "index_dir": INDEX_DIR}

DB_PATH = Path("data/logs.db"); DB_PATH.parent.mkdir(parents=True, exist_ok=True)
def init_db():
    conn = sqlite3.connect(DB_PATH); conn.execute("CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, ts TEXT, source TEXT, raw TEXT)"); conn.commit(); conn.close()
init_db()

@app.post("/logs/ingest", dependencies=[Depends(require_api_key)])
def ingest_logs(req: IngestLogsRequest):
    conn = sqlite3.connect(DB_PATH)
    for e in req.events: conn.execute("INSERT INTO events (ts, source, raw) VALUES (?, ?, ?)", (e.timestamp, e.source, e.raw))
    conn.commit(); conn.close()
    return {"ingested": len(req.events)}

@app.post("/logs/search", dependencies=[Depends(require_api_key)])
def search_logs(req: SearchLogsRequest):
    conn = sqlite3.connect(DB_PATH); cur = conn.cursor()
    if req.q: cur.execute("SELECT ts, source, raw FROM events WHERE raw LIKE ? ORDER BY id DESC LIMIT ?", (f"%{req.q}%", req.limit))
    else: cur.execute("SELECT ts, source, raw FROM events ORDER BY id DESC LIMIT ?", (req.limit,))
    rows = [{"timestamp": r[0], "source": r[1], "raw": r[2]} for r in cur.fetchall()]; conn.close()
    return {"events": rows}

@app.post("/ask", response_model=AskResponse, dependencies=[Depends(require_api_key)])
async def ask(req: AskRequest):
    try:
        ensemble, _, _ = init_retrievers()
        llm = get_llm(req.provider, req.model)
        docs = ensemble.get_relevant_documents(req.question)
        context_text = "\n\n".join(d.page_content for d in docs)
        prompt = f"Context:\n{context_text}\n\nQuestion: {req.question}\nAnswer:"
        resp = await ainvoke_with_timeout(llm, prompt)
        return AskResponse(answer=getattr(resp, "content", str(resp)), top_context=docs_to_context(docs))
    except Exception as e: raise HTTPException(status_code=500, detail=str(e))

@app.post("/map_to_mitre", response_model=MapResponse, dependencies=[Depends(require_api_key)])
async def map_to_mitre(req: MapRequest):
    try:
        ensemble, bm25, faiss_r = init_retrievers()
        
        # 1. KEYWORD EXTRACTION STEP
        # We use a cheap LLM call to get "Signal Only" keywords
        llm = get_llm() # Use default LLM
        clean_keywords = await extract_keywords(req.evidence, llm)
        print(f"DEBUG: Extracted Keywords: {clean_keywords}")

        # 2. CUSTOM ENSEMBLE LOGIC
        # BM25 gets Clean Keywords (Signal)
        # FAISS gets Raw Text (Context)
        
        sparse_docs = bm25.get_relevant_documents(clean_keywords)
        dense_docs = faiss_r.get_relevant_documents(req.evidence)
        
        # Manual Reciprocal Rank Fusion (RRF)
        # We reimplement RRF because standard EnsembleRetriever sends same query to both
        rrf_score = {}
        k = 60
        
        for rank, doc in enumerate(sparse_docs):
            # Boost BM25 if it found something specific
            doc_id = doc.metadata.get("id")
            if doc_id not in rrf_score: rrf_score[doc_id] = {"doc": doc, "score": 0.0}
            rrf_score[doc_id]["score"] += (1 / (rank + k)) * 2.0 # 2x Weight for Keyword Match

        for rank, doc in enumerate(dense_docs):
            doc_id = doc.metadata.get("id")
            if doc_id not in rrf_score: rrf_score[doc_id] = {"doc": doc, "score": 0.0}
            rrf_score[doc_id]["score"] += (1 / (rank + k))

        # Sort by RRF Score
        sorted_docs = sorted(rrf_score.values(), key=lambda x: x["score"], reverse=True)
        final_docs = [x["doc"] for x in sorted_docs[:10]]

        # 3. Result Formatting
        techniques = []
        for d in final_docs:
            ext_ids = d.metadata.get("external_ids") or []
            tid = next((x for x in ext_ids if str(x).upper().startswith("T")), None)
            techniques.append(TechniqueHit(technique_id=tid, name=d.metadata.get("name"), snippet=d.page_content[:280]))
        
        uniq = {}
        for t in techniques:
            if t.technique_id and t.technique_id not in uniq: uniq[t.technique_id] = t
            
        return MapResponse(techniques=list(uniq.values())[:5], top_context=docs_to_context(final_docs))
    except Exception as e: raise HTTPException(status_code=500, detail=str(e))

@app.post("/suggest_queries", response_model=SuggestQueryResponse, dependencies=[Depends(require_api_key)])
async def suggest_queries(req: SuggestQueryRequest):
    try:
        llm = get_llm(req.provider, req.model)
        style = siem_style(req.siem)
        prompt = f"Log:\n{req.log_excerpt}\n\nCreate 3 {style} queries:"
        resp = await ainvoke_with_timeout(llm, prompt)
        text = getattr(resp, "content", str(resp))
        lines = [l.strip("•- ") for l in text.splitlines() if l.strip()]
        return SuggestQueryResponse(queries=lines[:3] if lines else [text])
    except Exception as e: raise HTTPException(status_code=500, detail=str(e))

async def generic_mode_handler(mode: str, user_input: str, provider: str, model: str):
    ensemble, _, _ = init_retrievers()
    llm = get_llm(provider, model)
    docs = ensemble.get_relevant_documents(user_input)
    ctx = "\n\n".join(d.page_content for d in docs[:6])
    prompt = f"Mode: {mode}\nContext:\n{ctx}\nInput: {user_input}\nResponse:"
    resp = await ainvoke_with_timeout(llm, prompt)
    return getattr(resp, "content", str(resp))

@app.post("/compliance", dependencies=[Depends(require_api_key)])
async def compliance(req: ModeRequest): return {"mode": "compliance", "result": await generic_mode_handler("compliance", req.input, req.provider, req.model)}
@app.post("/forensics", dependencies=[Depends(require_api_key)])
async def forensics(req: ModeRequest): return {"mode": "forensics", "result": await generic_mode_handler("forensics", req.input, req.provider, req.model)}
@app.post("/ioc", dependencies=[Depends(require_api_key)])
async def ioc(req: ModeRequest): return {"mode": "ioc", "result": await generic_mode_handler("ioc", req.input, req.provider, req.model)}
@app.post("/malware", dependencies=[Depends(require_api_key)])
async def malware(req: ModeRequest): return {"mode": "malware", "result": await generic_mode_handler("malware", req.input, req.provider, req.model)}
@app.post("/patch", dependencies=[Depends(require_api_key)])
async def patch(req: ModeRequest): return {"mode": "patch", "result": await generic_mode_handler("patch", req.input, req.provider, req.model)}
@app.post("/phishing", dependencies=[Depends(require_api_key)])
async def phishing(req: ModeRequest): return {"mode": "phishing", "result": await generic_mode_handler("phishing", req.input, req.provider, req.model)}
@app.post("/risk", dependencies=[Depends(require_api_key)])
async def risk(req: ModeRequest): return {"mode": "risk", "result": await generic_mode_handler("risk", req.input, req.provider, req.model)}
@app.post("/threat_actor", dependencies=[Depends(require_api_key)])
async def threat_actor(req: ModeRequest): return {"mode": "threat_actor", "result": await generic_mode_handler("threat_actor", req.input, req.provider, req.model)}
@app.post("/vulnerability", dependencies=[Depends(require_api_key)])
async def vulnerability(req: ModeRequest): return {"mode": "vulnerability", "result": await generic_mode_handler("vulnerability", req.input, req.provider, req.model)}
@app.post("/yara", dependencies=[Depends(require_api_key)])
async def yara(req: ModeRequest): return {"mode": "yara", "result": await generic_mode_handler("yara", req.input, req.provider, req.model)}

@app.get("/")
def root():
    return {
        "status": "ok",
        "endpoints": ["/health", "/ask", "/map_to_mitre", "/suggest_queries",
                      "/logs/ingest", "/logs/search",
                      "/compliance","/forensics","/ioc","/malware","/patch","/phishing",
                      "/risk","/threat_actor","/vulnerability","/yara"]
    }
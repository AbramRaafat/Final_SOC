"""
Technique-centric MITRE ATT&CK FAISS builder with Graph-Lite Enrichment.
OPTIMIZED FOR BAAI/bge-m3 (8192 Token Context) or BGE-Small (Atomic Docs).

Features:
- Multi-Hop Graph Enrichment: Injects Malware, Tools, Threat Actors, and Mitigations.
- Domain Poisoning: Correctly handles Enterprise vs Mobile.
- Atomic Indexing: 1 Technique = 1 Document.
"""

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Set, Optional

import requests
from tqdm import tqdm
import faiss

from langchain.docstore.document import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.docstore.in_memory import InMemoryDocstore

# MITRE ATT&CK STIX Data Sources
MITRE_SOURCES = {
    "enterprise": "https://raw.githubusercontent.com/mitre/cti/master/enterprise-attack/enterprise-attack.json",
    "mobile": "https://raw.githubusercontent.com/mitre/cti/master/mobile-attack/mobile-attack.json",
    "ics": "https://raw.githubusercontent.com/mitre/cti/master/ics-attack/ics-attack.json",
}

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def fetch_json(url: str) -> Dict[str, Any]:
    print(f"Fetching {url}...")
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    return r.json()

# --- MITRE PARSING HELPERS ---

def mitre_ids(o: Dict[str, Any]) -> List[str]:
    out = []
    for ref in o.get("external_references", []) or []:
        if ref.get("source_name") == "mitre-attack" and ref.get("external_id"):
            out.append(ref["external_id"])
    return out

def mitre_tactics(o: Dict[str, Any]) -> List[str]:
    t = []
    for p in o.get("kill_chain_phases", []) or []:
        if p.get("phase_name"):
            t.append(p["phase_name"])
    return sorted(set(t))

def platforms(o: Dict[str, Any]) -> List[str]:
    return o.get("x_mitre_platforms", []) or o.get("x_mitre_platforms_v2", []) or []

def is_current(o: Dict[str, Any]) -> bool:
    return not o.get("revoked") and not o.get("x_mitre_deprecated")

# --- GRAPH ENRICHMENT LOGIC ---

def build_graph_enrichment(bundles: List[Dict[str, Any]]) -> Dict[str, Dict[str, Set[str]]]:
    """
    Builds a graph of:
    - Malware/Tools -> uses -> Technique
    - Intrusion Set (Actor) -> uses -> Technique
    - Mitigation -> mitigates -> Technique
    """
    print("Building Knowledge Graph (Actors, Malware, Mitigations)...")
    
    id_to_name = {}
    stix_to_tid = {}
    relationships = []

    for bundle in bundles:
        for o in bundle.get("objects", []):
            type_ = o.get("type")
            id_ = o.get("id")
            
            if type_ in ["malware", "tool", "intrusion-set", "course-of-action"]:
                id_to_name[id_] = o.get("name", "Unknown")
            
            elif type_ == "attack-pattern":
                tids = mitre_ids(o)
                if tids:
                    stix_to_tid[id_] = tids[0]
            
            elif type_ == "relationship":
                relationships.append(o)

    enrichment = {}

    for rel in relationships:
        source_id = rel.get("source_ref")
        target_id = rel.get("target_ref")
        rel_type = rel.get("relationship_type")
        
        # CASE A: [Actor/Malware] --uses--> [Technique]
        if rel_type == "uses" and target_id in stix_to_tid and source_id in id_to_name:
            tid = stix_to_tid[target_id]
            name = id_to_name[source_id]
            
            if tid not in enrichment: enrichment[tid] = {"malware": set(), "actors": set(), "mitigations": set()}
            
            if "intrusion-set" in source_id:
                enrichment[tid]["actors"].add(name)
            else:
                enrichment[tid]["malware"].add(name)
                
        # CASE B: [Mitigation] --mitigates--> [Technique]
        elif rel_type == "mitigates" and target_id in stix_to_tid and source_id in id_to_name:
            tid = stix_to_tid[target_id]
            name = id_to_name[source_id]
            
            if tid not in enrichment: enrichment[tid] = {"malware": set(), "actors": set(), "mitigations": set()}
            enrichment[tid]["mitigations"].add(name)
            
    print(f"Enriched {len(enrichment)} techniques with graph connections.")
    return enrichment

# --- DOCUMENT CONSTRUCTION ---

def prepare_docs(sources: List[str], bundles: List[Dict[str, Any]], enrichment: Dict[str, Any]) -> List[Document]:
    docs = []
    
    for source_domain, bundle in zip(sources, bundles):
        for o in bundle.get("objects", []):
            if o.get("type") != "attack-pattern" or not is_current(o):
                continue
                
            ext = mitre_ids(o)
            if not any(str(x).upper().startswith("T") for x in ext):
                continue
                
            tid = ext[0]
            name = o.get("name", "Unknown")
            
            # Fetch Graph Data
            graph_text = ""
            if tid in enrichment:
                data = enrichment[tid]
                if data["malware"]:
                    graph_text += f"Used by Software: {', '.join(sorted(data['malware']))}\n"
                if data["actors"]:
                    graph_text += f"Used by Groups: {', '.join(sorted(data['actors']))}\n"
                if data["mitigations"]:
                    graph_text += f"Mitigated by: {', '.join(sorted(data['mitigations']))}\n"

            # Construct Content
            text = (
                f"Domain: {source_domain.title()}\n"
                f"Technique: {name} ({tid})\n"
                f"{graph_text}"  # <-- INJECTED GRAPH DATA
                f"Tactics: {', '.join(mitre_tactics(o))}\n"
                f"Platforms: {', '.join(platforms(o))}\n"
                f"Description: {o.get('description', '')}\n"
                f"Detection: {o.get('x_mitre_detection', '')}"
            )
            
            metadata = {
                "id": o.get("id"),
                "type": "attack-pattern",
                "name": name,
                "external_ids": ext,
                "domain": source_domain,
                "tactics": mitre_tactics(o)
            }
            docs.append(Document(page_content=text, metadata=metadata))
            
    return docs

def save_artifacts(out_dir: Path, db: FAISS, chunks: List[Document], embed_model: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(db.index, str(out_dir / "index.faiss"))
    with (out_dir / "index_to_docstore_id.json").open("w", encoding="utf-8") as f:
        json.dump({int(k): v for k, v in db.index_to_docstore_id.items()}, f)
    
    docs_path = out_dir / "docs.jsonl"
    ds = db.docstore
    if not isinstance(ds, InMemoryDocstore):
        raise RuntimeError("Docstore must be in-memory.")
        
    with docs_path.open("w", encoding="utf-8") as f:
        for did, d in ds._dict.items():
            rec = {"id": did, "page_content": d.page_content, "metadata": d.metadata}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    manifest = {
        "created_at": datetime.utcnow().isoformat() + "Z",
        "embed_model": embed_model,
        "counts": {"documents": len(chunks), "index_vectors": db.index.ntotal},
        "files": {
            "index.faiss": {"sha256": sha256_file(out_dir / "index.faiss")},
            "index_to_docstore_id.json": {"sha256": sha256_file(out_dir / "index_to_docstore_id.json")},
            "docs.jsonl": {"sha256": sha256_file(docs_path)},
        },
        "version": 4 # Graph-Enhanced
    }
    with (out_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--release-tag", default="enriched_graph")
    args = ap.parse_args()

    sources = ["enterprise", "mobile", "ics"]
    print(f"Fetching bundles: {sources}")
    bundles = [fetch_json(MITRE_SOURCES[s]) for s in sources]
    
    enrichment = build_graph_enrichment(bundles)
    docs = prepare_docs(sources, bundles, enrichment)
    print(f"Prepared {len(docs)} graph-enriched documents.")

    print(f"Loading Model: {args.embed_model}...")
    embeddings = HuggingFaceEmbeddings(
        model_name=args.embed_model,
        encode_kwargs={"normalize_embeddings": True, "batch_size": 32}
    )
    
    print("Indexing FAISS...")
    db = FAISS.from_documents(docs, embeddings)
    
    out_dir = args.out_dir / f"{args.release_tag}_{int(time.time())}"
    save_artifacts(out_dir, db, docs, args.embed_model)
    print(f"Success! Artifacts saved to: {out_dir.resolve()}")

if __name__ == "__main__":
    main()
"""
Technique-centric MITRE ATT&CK FAISS builder with Relationship Enrichment.
OPTIMIZED FOR BAAI/bge-m3 (8192 Token Context).

- Model: Upgraded to 'BAAI/bge-m3' to prevent truncation of injected keywords.
- Chunking: Removed recursive splitting. Techniques are indexed as ATOMIC documents.
- Enrichment: Injects Malware/Tool relationships to bridge the semantic gap.
- Bug Fix: Correctly assigns 'domain' (Enterprise/Mobile/ICS) by tracking source.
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
    """Extracts T-IDs (e.g., T1554) from external references."""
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
    """Filters out revoked or deprecated items."""
    return not o.get("revoked") and not o.get("x_mitre_deprecated")

# --- RELATIONSHIP ENRICHMENT ---

def build_enrichment_map(sources: List[str], bundles: List[Dict[str, Any]]) -> Dict[str, Set[str]]:
    """
    Parses 'relationship' objects to find which Malware/Tools use which Techniques.
    Returns: { 'T1554': {'Bushwalk', 'China Chopper'}, ... }
    """
    print("Building Relationship Map (Software -> Techniques)...")
    
    stix_to_name = {}
    stix_to_tid = {}
    relationships = []

    # Iterate sources and bundles together, though for mapping we just need the objects
    for bundle in bundles:
        for o in bundle.get("objects", []):
            type_ = o.get("type")
            id_ = o.get("id")
            
            if type_ in ["malware", "tool", "intrusion-set"]:
                stix_to_name[id_] = o.get("name", "Unknown")
            
            elif type_ == "attack-pattern":
                tids = mitre_ids(o)
                if tids:
                    stix_to_tid[id_] = tids[0] # Map STIX ID to T-ID
            
            elif type_ == "relationship":
                relationships.append(o)

    # Map: Technique_ID -> Set of Malware Names
    enrichment = {}
    
    for rel in relationships:
        if rel.get("relationship_type") != "uses":
            continue
        
        source = rel.get("source_ref") # Malware ID
        target = rel.get("target_ref") # Technique ID
        
        if source in stix_to_name and target in stix_to_tid:
            tid = stix_to_tid[target]
            malware_name = stix_to_name[source]
            
            if tid not in enrichment:
                enrichment[tid] = set()
            enrichment[tid].add(malware_name)
            
    print(f"Enriched {len(enrichment)} techniques with related software.")
    return enrichment

# --- DOCUMENT CONSTRUCTION ---

def prepare_docs(sources: List[str], bundles: List[Dict[str, Any]], enrichment: Dict[str, Set[str]]) -> List[Document]:
    docs = []
    
    # FIX: Iterate over sources and bundles TOGETHER to track Domain correctly
    for source_domain, bundle in zip(sources, bundles):
        for o in bundle.get("objects", []):
            if o.get("type") != "attack-pattern" or not is_current(o):
                continue
                
            ext = mitre_ids(o)
            # Must have a T-ID
            if not any(str(x).upper().startswith("T") for x in ext):
                continue
                
            tid = ext[0]
            name = o.get("name", "Unknown")
            
            # Get Enrichment (Malware Names)
            related_tools = ""
            if tid in enrichment:
                # Sorted list for determinism
                tool_list = sorted(list(enrichment[tid]))
                related_tools = f"Used by Malware/Tools: {', '.join(tool_list)}"

            # Construct Content
            # We explicitly add 'Domain: X' to the text to fix the retrieval confusion
            text = (
                f"Domain: {source_domain.title()}\n"
                f"Technique: {name} ({tid})\n"
                f"Tactics: {', '.join(mitre_tactics(o))}\n"
                f"Platforms: {', '.join(platforms(o))}\n"
                f"{related_tools}\n"
                f"Description: {o.get('description', '')}\n"
                f"Detection: {o.get('x_mitre_detection', '')}"
            )
            
            metadata = {
                "id": o.get("id"),
                "type": "attack-pattern",
                "name": name,
                "external_ids": ext,
                "domain": source_domain, # FIX: Explicitly set domain from the source loop
                "tactics": mitre_tactics(o)
            }
            
            docs.append(Document(page_content=text, metadata=metadata))
            
    return docs

def save_artifacts(out_dir: Path, db: FAISS, chunks: List[Document], embed_model: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print("Saving FAISS index...")
    faiss.write_index(db.index, str(out_dir / "index.faiss"))
    
    with (out_dir / "index_to_docstore_id.json").open("w", encoding="utf-8") as f:
        json.dump({int(k): v for k, v in db.index_to_docstore_id.items()}, f)

    print("Saving Docstore...")
    docs_path = out_dir / "docs.jsonl"
    ds = db.docstore
    # Type check for safety
    if not isinstance(ds, InMemoryDocstore):
        raise RuntimeError("Docstore must be in-memory for export.")
        
    with docs_path.open("w", encoding="utf-8") as f:
        for did, d in ds._dict.items():
            rec = {"id": did, "page_content": d.page_content, "metadata": d.metadata}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Manifest for the hardened loader
    manifest = {
        "created_at": datetime.utcnow().isoformat() + "Z",
        "embed_model": embed_model,
        "counts": {"documents": len(chunks), "index_vectors": db.index.ntotal},
        "files": {
            "index.faiss": {"sha256": sha256_file(out_dir / "index.faiss")},
            "index_to_docstore_id.json": {"sha256": sha256_file(out_dir / "index_to_docstore_id.json")},
            "docs.jsonl": {"sha256": sha256_file(docs_path)},
        },
        "version": 3
    }
    with (out_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

def main():
    ap = argparse.ArgumentParser(description="Build MITRE Index (BGE-M3 Optimized)")
    ap.add_argument("--out-dir", type=Path, required=True)
    # Default changed to BGE-M3 for better performance
    ap.add_argument("--embed-model", default="BAAI/bge-m3", help="Must support 8k+ context")
    ap.add_argument("--release-tag", default="enriched_m3")
    args = ap.parse_args()

    # 1. Fetch Data
    sources = ["enterprise", "mobile", "ics"]
    print(f"Fetching bundles: {sources}")
    bundles = [fetch_json(MITRE_SOURCES[s]) for s in sources]
    
    # 2. Build Enrichment Map
    enrichment = build_enrichment_map(sources, bundles)
    
    # 3. Prepare Atomic Documents (No Chunking needed for Techniques)
    # FIX: Passing 'sources' here ensures the domain logic works
    docs = prepare_docs(sources, bundles, enrichment)
    print(f"Prepared {len(docs)} atomic documents.")

    # 4. Embed & Index
    # We do NOT use a TextSplitter. We index the full document as 'bge-m3' handles 8k tokens.
    print(f"Loading Model: {args.embed_model}...")
    embeddings = HuggingFaceEmbeddings(
        model_name=args.embed_model,
        encode_kwargs={"normalize_embeddings": True, "batch_size": 16} # Lower batch size for large model
    )
    
    print("Indexing FAISS...")
    db = FAISS.from_documents(docs, embeddings)
    
    # 5. Save
    out_dir = args.out_dir / f"{args.release_tag}_{int(time.time())}"
    save_artifacts(out_dir, db, docs, args.embed_model)
    print(f"Success! Artifacts saved to: {out_dir.resolve()}")

if __name__ == "__main__":
    main()
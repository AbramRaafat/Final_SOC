import json
import sys
from pathlib import Path
from rank_bm25 import BM25Okapi
from langchain.docstore.document import Document

# --- Configuration ---
BENCHMARK_FILE = "data/mitre_mapping_benchmark.json"
# Path to your latest small index docstore
INDEX_FILE = "indexes/mitre_bge_small_final/enriched_small_1763764735/docs.jsonl"

def load_docs(path):
    docs = []
    if not Path(path).exists():
        print(f"❌ Index file not found: {path}")
        sys.exit(1)
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            docs.append(Document(page_content=data['page_content'], metadata=data['metadata']))
    return docs

def analyze_query(evidence_text, target_tid, docs, bm25):
    print(f"\n🔍 ANALYZING EVIDENCE: '{evidence_text[:60]}...'")
    print(f"   Target Technique: {target_tid}")

    # 1. Tokenize Query (Simple whitespace split, similar to default BM25)
    #    We lowercase to match standard preprocessing
    query_tokens = evidence_text.lower().split()
    
    # 2. Find the Target Document in the Index
    target_doc = next((d for d in docs if target_tid in d.metadata.get('external_ids', [])), None)
    
    if not target_doc:
        print(f"❌ Target Document ({target_tid}) NOT FOUND in Index! (Check build script)")
        return

    print(f"✅ Target Document Found: {target_doc.metadata['name']}")
    
    # 3. Analyze Keyword Matches
    doc_tokens = target_doc.page_content.lower().split()
    
    # Intersection: What words in the query actually exist in the target doc?
    overlap = [word for word in query_tokens if word in doc_tokens]
    
    # Rare words check (Simulated IDF check)
    # We print matched words that represent specific entities vs generic ones
    print(f"   📝 Matched Tokens ({len(overlap)}): {overlap}")
    
    # 4. Check Rank
    scores = bm25.get_scores(query_tokens)
    target_idx = docs.index(target_doc)
    target_score = scores[target_idx]
    
    # Sort to find rank
    sorted_idxs = scores.argsort()[::-1]
    rank = list(sorted_idxs).index(target_idx) + 1
    
    print(f"   📊 BM25 Score: {target_score:.4f}")
    print(f"   🏅 BM25 Rank:  #{rank} (out of {len(docs)})")
    
    if rank > 1:
        print(f"   ⚠️  Outranked by {rank-1} documents. Top 3 Distractors:")
        for i in range(min(3, rank-1)):
            bad_idx = sorted_idxs[i]
            bad_doc = docs[bad_idx]
            print(f"      #{i+1}: {bad_doc.metadata['name']} (Score: {scores[bad_idx]:.4f})")
            # Show why it matched
            bad_tokens = bad_doc.page_content.lower().split()
            bad_overlap = [w for w in query_tokens if w in bad_tokens]
            print(f"           Matched: {bad_overlap[:10]}...")

def main():
    # 1. Setup BM25
    print("Loading Index and building BM25...")
    docs = load_docs(INDEX_FILE)
    tokenized_corpus = [doc.page_content.lower().split() for doc in docs]
    bm25 = BM25Okapi(tokenized_corpus)
    
    # 2. Load Benchmark
    with open(BENCHMARK_FILE, 'r') as f:
        benchmark = json.load(f)
        
    # 3. Analyze specific failure cases
    # Case 0: BUSHWALK (Target: T1505, T1554)
    analyze_query(benchmark[0]['evidence_text'], "T1554", docs, bm25)
    
    # Case 1: AbstractEmu (Target: T1626)
    analyze_query(benchmark[1]['evidence_text'], "T1626", docs, bm25)

if __name__ == "__main__":
    main()
"""
scripts/debug_benchmark.py

A modified evaluation script that prints detailed comparisons 
between Ground Truth and Predictions to debug low accuracy scores.
"""

import os
import json
import requests
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# --- Config ---
DEFAULT_BENCHMARK_FILE = "data/mitre_mapping_benchmark.json"
DEFAULT_API_BASE = os.getenv("API_BASE", "http://127.0.0.1:8000")
API_KEY = os.getenv("SOC_API_KEY")
ENDPOINT_PATH = "/map_to_mitre"

def load_benchmark_data(filepath: Path) -> list:
    with open(filepath, 'r') as f:
        return json.load(f)

def call_copilot_api(api_base, evidence, api_key):
    url = f"{api_base.rstrip('/')}{ENDPOINT_PATH}"
    headers = {"X-API-Key": api_key}
    try:
        r = requests.post(url, json={"evidence": evidence}, headers=headers, timeout=300)
        r.raise_for_status()
        # Extract IDs from the response
        return [t.get("technique_id") for t in r.json().get("techniques", []) if t.get("technique_id")]
    except Exception as e:
        print(f"[!] API Error: {e}")
        return []

def run_debug_evaluation(api_base, benchmark_data, api_key):
    print(f"🔍 DEBUGGING: Running on {len(benchmark_data)} records...")
    print("="*60)
    
    mismatches_printed = 0
    
    for i, record in enumerate(benchmark_data):
        evidence = record.get("evidence_text")
        ground_truth = set(record.get("ground_truth_techniques", []))
        
        # Call API
        predicted_list = call_copilot_api(api_base, evidence, api_key)
        predicted = set(predicted_list)
        
        # Calculate Intersection
        intersection = ground_truth.intersection(predicted)
        
        # If the result is NOT perfect, print it (limit to first 5)
        if len(intersection) == 0 and mismatches_printed < 5:
            print(f"\n🚩 MISMATCH #{mismatches_printed + 1} (Record Index {i})")
            print(f"📝 Evidence Snippet: {evidence[:100]}...")
            print("-" * 30)
            print(f"✅ Ground Truth ({len(ground_truth)}): {sorted(list(ground_truth))}")
            print(f"🤖 Prediction   ({len(predicted)}):    {sorted(list(predicted))}")
            print("-" * 30)
            
            # --- AUTOMATED DIAGNOSIS ---
            # Check for Sub-technique mismatch (e.g., GT has T1059, Pred has T1059.001)
            gt_parents = {x.split('.')[0] for x in ground_truth}
            pred_parents = {x.split('.')[0] for x in predicted}
            parent_overlap = gt_parents.intersection(pred_parents)
            
            if len(parent_overlap) > 0:
                print(f"💡 DIAGNOSIS: Sub-technique Mismatch Detected!")
                print(f"   If we ignore sub-techniques, they match on: {parent_overlap}")
                print(f"   Consider stripping '.xxx' in your evaluation logic.")
            else:
                print(f"💡 DIAGNOSIS: Total Hallucination / Retrieval Failure.")
            
            print("="*60)
            mismatches_printed += 1

    if mismatches_printed == 0:
        print("🎉 Amazing! No mismatches found in the first batch.")

if __name__ == "__main__":
    if not API_KEY:
        print("Error: SOC_API_KEY not set.")
        sys.exit(1)
        
    path = Path(DEFAULT_BENCHMARK_FILE)
    if not path.exists():
        print(f"Benchmark file not found: {path}")
        sys.exit(1)
        
    data = load_benchmark_data(path)
    run_debug_evaluation(DEFAULT_API_BASE, data, API_KEY)
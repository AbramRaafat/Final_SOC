import requests
import json
import pandas as pd
from pathlib import Path

# --- Config ---
BENCHMARK_FILE = "data/mitre_mapping_benchmark.json"
API_URL = "http://127.0.0.1:8000/map_to_mitre"
API_KEY = "pEmdhpa6jwMt0VJQ50V2n96uyJbl5h1T" # Ensure this matches your .env

EXPERIMENTS = [
    {"name": "Dense Only (Baseline)", "weights": [0.0, 1.0]},
    {"name": "BM25 Only",             "weights": [1.0, 0.0]},
    {"name": "Hybrid (Equal)",        "weights": [0.5, 0.5]},
    {"name": "Hybrid (Dense Leaning)", "weights": [0.2, 0.8]},
    {"name": "Hybrid (BM25 Leaning)", "weights": [0.8, 0.2]},
]

def load_benchmark(filepath):
    with open(filepath, 'r') as f:
        return json.load(f)

def run_experiment(name, weights, data):
    print(f"\n🧪 Running: {name} (Weights: {weights})")
    hits = 0
    total = 0
    
    for record in data:
        evidence = record.get("evidence_text")
        # Normalize Ground Truth (strip sub-techniques)
        ground_truth = set([x.split('.')[0] for x in record.get("ground_truth_techniques", [])])
        
        try:
            payload = {"evidence": evidence, "custom_weights": weights}
            headers = {"X-API-Key": API_KEY}
            
            r = requests.post(API_URL, json=payload, headers=headers, timeout=30)
            if r.status_code != 200: continue
            
            # Normalize Prediction
            raw_preds = [t['technique_id'] for t in r.json().get("techniques", []) if t['technique_id']]
            preds = [p.split('.')[0] for p in raw_preds]
            
            if preds and preds[0] in ground_truth:
                hits += 1
            total += 1
        except:
            continue
            
    acc = (hits / total) * 100 if total > 0 else 0
    print(f"   -> Top-1 Accuracy: {acc:.2f}%")
    return {"Experiment": name, "Accuracy": acc, "Weights": str(weights)}

if __name__ == "__main__":
    data = load_benchmark(BENCHMARK_FILE)
    results = []
    for exp in EXPERIMENTS:
        results.append(run_experiment(exp["name"], exp["weights"], data))
        
    print("\n=== 📊 FINAL ABLATION RESULTS ===")
    print(pd.DataFrame(results).sort_values("Accuracy", ascending=False))
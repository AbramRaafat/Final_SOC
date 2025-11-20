"""
build_benchmark_dataset.py

This script downloads the 'cti-ate' (ATT&CK Technique Extraction) split from
the 'AI4Sec/cti-bench' dataset, preprocesses it, and creates a clean 
benchmark file in JSON format.

This benchmark is specifically for evaluating the '/map_to_mitre' endpoint.

CRITICAL PREPROCESSING NOTE:
This script intentionally uses the 'Description' column as the input 
('evidence_text') and 'GT' as the ground truth. It discards the 'Prompt' 
column to prevent data leakage, as the 'Prompt' column contains instructions
that would invalidate the test.

### CHANGED ###
This script now performs BALANCED SAMPLING to ensure an even split
between 'Enterprise' and 'Mobile' platforms in the final benchmark.
"""

import pandas as pd
import requests
import io
import json
import argparse
import sys
from pathlib import Path

# The official TSV file from the dataset repo
DATASET_URL = "https://huggingface.co/datasets/AI4Sec/cti-bench/raw/main/cti-ate.tsv"
DEFAULT_OUTPUT_FILE = "data/mitre_mapping_benchmark.json"
DEFAULT_SAMPLE_SIZE = 50

def download_data(url: str) -> pd.DataFrame:
    """Downloads the TSV dataset from HuggingFace."""
    print(f"Downloading dataset from: {url}")
    try:
        response = requests.get(url)
        response.raise_for_status()
        
        # Load the TSV file into a pandas DataFrame
        df = pd.read_csv(io.StringIO(response.text), sep='\t')
        
        print("Dataset loaded successfully directly from URL!")
        print(f"\nInitial Columns Found: {df.columns.tolist()}")
        return df
    except Exception as e:
        print(f"Failed to download or parse dataset: {e}", file=sys.stderr)
        sys.exit(1)

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepares the CTIBench ATE split for evaluation, fixing data leakage.
    - Uses 'Description' as the input evidence.
    - Uses 'GT' as the ground truth techniques.
    - ### CHANGED ### Keeps 'Platform' for stratified sampling.
    - Discards all other columns (like 'Prompt').
    """
    print("Preprocessing data and fixing data leakage...")
    
    # --- THIS IS THE CRITICAL FIX ---
    # We must use 'Description' for input, 'GT' for ground truth,
    # and 'Platform' for sampling.
    required_cols = {'Description', 'GT', 'Platform'} ### CHANGED ###
    if not required_cols.issubset(df.columns):
        missing = required_cols - set(df.columns)
        raise KeyError(f"Expected columns {missing} not found in the DataFrame.")
    
    # Select *only* the columns we need
    df_processed = df[['Description', 'GT', 'Platform']].copy() ### CHANGED ###
    
    # Rename columns to our schema
    df_processed = df_processed.rename(columns={
        'Description': 'evidence_text',         # This is our API INPUT
        'GT': 'ground_truth_techniques',  # This is our GROUND TRUTH
        'Platform': 'platform'            # Kept for sampling
    })
    
    # Clean the ground truth techniques (split string into a list)
    df_processed['ground_truth_techniques'] = df_processed['ground_truth_techniques'].astype(str).str.split(',')
    
    # Remove any leading/trailing whitespace from technique IDs
    df_processed['ground_truth_techniques'] = df_processed['ground_truth_techniques'].apply(
        lambda techniques: [t.strip() for t in techniques] if isinstance(techniques, list) else []
    )
    
    print("Preprocessing complete.")
    return df_processed

def main(args):
    """Main execution function."""
    df = download_data(args.url)
    df_clean = preprocess_data(df)
    
    ### CHANGED ### - Replaced simple sampling with balanced sampling
    
    print(f"Performing balanced sampling for {args.sample_size} records...")

    # Filter for only the platforms we care about
    platforms_to_sample = ['Enterprise', 'Mobile']
    df_filtered = df_clean[df_clean['platform'].isin(platforms_to_sample)]

    df_ent = df_filtered[df_filtered['platform'] == 'Enterprise']
    df_mob = df_filtered[df_filtered['platform'] == 'Mobile']
    
    print(f"Total records found: Enterprise={len(df_ent)}, Mobile={len(df_mob)}")

    # Calculate samples per group (e.g., 50 / 2 = 25)
    n_per_group = args.sample_size // len(platforms_to_sample)
    
    # Take samples, ensuring we don't take more than exist
    mob_samples = df_mob.sample(
        n=min(n_per_group, len(df_mob)), 
        random_state=42
    )
    
    # Fill the remaining size from Enterprise
    remaining_size = args.sample_size - len(mob_samples)
    ent_samples = df_ent.sample(
        n=min(remaining_size, len(df_ent)), 
        random_state=42
    )
    
    # Concatenate and shuffle the final benchmark dataset
    benchmark_subset = pd.concat([ent_samples, mob_samples]).sample(
        frac=1, 
        random_state=42
    )
    
    print(f"Created balanced sample of size: {len(benchmark_subset)} ({len(ent_samples)} Ent, {len(mob_samples)} Mob)")
    
    # Drop the 'platform' column as it's no longer needed in the final JSON
    eval_data = benchmark_subset.drop(columns=['platform']).to_dict('records')
    ### END CHANGED ###
    
    print(f"\nSuccessfully created a benchmark subset with {len(eval_data)} questions.")
    print("Example of one record:")
    print(json.dumps(eval_data[0], indent=2))
    
    # Save the benchmark subset to a file
    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True) # Ensure data/ dir exists
    
    with open(out_path, 'w') as f:
        json.dump(eval_data, f, indent=4)

    print(f"\nBenchmark subset saved to '{out_path}'")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download and preprocess the CTI-Bench ATE dataset for evaluation."
    )
    parser.add_argument(
        "--url", 
        type=str, 
        default=DATASET_URL, 
        help="The URL to the cti-ate.tsv file."
    )
    parser.add_argument(
        "--sample-size", 
        type=int, 
        default=DEFAULT_SAMPLE_SIZE, 
        help="Number of records to sample for the benchmark."
    )
    parser.add_argument(
        "--out-file", 
        type=str, 
        default=DEFAULT_OUTPUT_FILE, 
        help="Output path for the JSON benchmark file."
    )
    
    args = parser.parse_args()
    main(args)
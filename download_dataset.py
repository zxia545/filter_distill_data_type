#!/usr/bin/env python3
"""
Script to download DistilQwen_1M dataset from HuggingFace and sample 200k instructions.
"""

import argparse
import random
from datasets import load_dataset
from utils import write_jsonl


def download_and_sample_dataset(output_path: str, sample_size: int = 200000, seed: int = 42):
    """
    Download the DistilQwen_1M dataset and sample instructions.
    
    Args:
        output_path: Path to save the sampled JSONL file
        sample_size: Number of samples to extract (default: 200000)
        seed: Random seed for reproducibility
    """
    print(f"[INFO] Loading dataset alibaba-pai/DistilQwen_1M from HuggingFace...")
    dataset = load_dataset("alibaba-pai/DistilQwen_1M", split="train")
    
    print(f"[INFO] Total dataset size: {len(dataset)}")
    
    # Set random seed for reproducibility
    random.seed(seed)
    
    # Sample indices
    total_size = len(dataset)
    if sample_size > total_size:
        print(f"[WARNING] Requested sample size {sample_size} exceeds dataset size {total_size}. Using full dataset.")
        sample_size = total_size
    
    sampled_indices = random.sample(range(total_size), sample_size)
    
    print(f"[INFO] Sampling {sample_size} entries...")
    
    # Extract sampled data
    sampled_data = []
    for idx, sample_idx in enumerate(sampled_indices):
        item = dataset[sample_idx]
        # Create output format with id and instruction
        sampled_data.append({
            "id": idx,
            "instruction": item.get("instruct", item.get("instruction", "")),
            "output": item.get("output", "")
        })
        
        if (idx + 1) % 10000 == 0:
            print(f"[INFO] Processed {idx + 1}/{sample_size} samples...")
    
    # Write to JSONL
    print(f"[INFO] Writing sampled data to {output_path}...")
    write_jsonl(output_path, sampled_data)
    
    print(f"[INFO] Successfully saved {len(sampled_data)} samples to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Download and sample DistilQwen_1M dataset from HuggingFace"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/distilqwen_200k.jsonl",
        help="Output path for sampled JSONL file (default: data/distilqwen_200k.jsonl)"
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=200000,
        help="Number of samples to extract (default: 200000)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    
    args = parser.parse_args()
    
    download_and_sample_dataset(
        output_path=args.output,
        sample_size=args.sample_size,
        seed=args.seed
    )


if __name__ == "__main__":
    main()

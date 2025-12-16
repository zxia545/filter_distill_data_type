#!/usr/bin/env python3
"""
Script to download DeepScaleR-Preview-Dataset from HuggingFace and split into train/val.
"""

import argparse
import random
from datasets import load_dataset
from utils import write_jsonl


def download_and_split_dataset(
    train_output_path: str,
    val_output_path: str,
    val_size: int = 1000,
    seed: int = 42
):
    """
    Download the DeepScaleR-Preview-Dataset and split into train/val.
    
    Args:
        train_output_path: Path to save the training JSONL file
        val_output_path: Path to save the validation JSONL file
        val_size: Number of samples for validation set (default: 1000)
        seed: Random seed for reproducibility
    """
    print(f"[INFO] Loading dataset agentica-org/DeepScaleR-Preview-Dataset from HuggingFace...")
    dataset = load_dataset("agentica-org/DeepScaleR-Preview-Dataset", split="train")
    
    print(f"[INFO] Total dataset size: {len(dataset)}")
    
    # Set random seed for reproducibility
    random.seed(seed)
    
    # Get all indices and shuffle them
    total_size = len(dataset)
    all_indices = list(range(total_size))
    random.shuffle(all_indices)
    
    # Split into validation and training
    val_indices = all_indices[:val_size]
    train_indices = all_indices[val_size:]
    
    print(f"[INFO] Splitting into {len(train_indices)} training and {len(val_indices)} validation samples...")
    
    # Process validation data
    val_data = []
    for idx, sample_idx in enumerate(val_indices):
        item = dataset[sample_idx]
        val_data.append({
            "id": idx,
            "instruction": item.get("problem", ""),
            "answer": item.get("answer", ""),
            "solution": item.get("solution", ""),
            "category": "DeepScaler"
        })
    
    # Process training data
    train_data = []
    for idx, sample_idx in enumerate(train_indices):
        item = dataset[sample_idx]
        train_data.append({
            "id": idx,
            "instruction": item.get("problem", ""),
            "answer": item.get("answer", ""),
            "solution": item.get("solution", ""),
            "category": "DeepScaler"
        })
        
        if (idx + 1) % 5000 == 0:
            print(f"[INFO] Processed {idx + 1}/{len(train_indices)} training samples...")
    
    # Write validation data
    print(f"[INFO] Writing validation data to {val_output_path}...")
    write_jsonl(val_output_path, val_data)
    print(f"[INFO] Successfully saved {len(val_data)} validation samples")
    
    # Write training data
    print(f"[INFO] Writing training data to {train_output_path}...")
    write_jsonl(train_output_path, train_data)
    print(f"[INFO] Successfully saved {len(train_data)} training samples")
    
    print(f"\n[SUMMARY]")
    print(f"  Total samples: {total_size}")
    print(f"  Training samples: {len(train_data)}")
    print(f"  Validation samples: {len(val_data)}")


def main():
    parser = argparse.ArgumentParser(
        description="Download and split DeepScaleR-Preview-Dataset from HuggingFace"
    )
    parser.add_argument(
        "--train_output",
        type=str,
        default="distill_folder_1217/train_dataset/deepscaler_train_dataset_v0.jsonl",
        help="Output path for training JSONL file"
    )
    parser.add_argument(
        "--val_output",
        type=str,
        default="distill_folder_1217/val_dataset/deepscaler_val_dataset_v0.jsonl",
        help="Output path for validation JSONL file"
    )
    parser.add_argument(
        "--val_size",
        type=int,
        default=1000,
        help="Number of samples for validation set (default: 1000)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    
    args = parser.parse_args()
    
    download_and_split_dataset(
        train_output_path=args.train_output,
        val_output_path=args.val_output,
        val_size=args.val_size,
        seed=args.seed
    )


if __name__ == "__main__":
    main()

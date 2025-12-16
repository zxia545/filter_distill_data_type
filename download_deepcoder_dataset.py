#!/usr/bin/env python3
"""
Script to download DeepCoder-Preview-Dataset from HuggingFace, analyze lengths,
filter out extremely long items, and split into train/val.
"""

import argparse
import random
import json
from datasets import load_dataset
from utils import write_jsonl
import matplotlib.pyplot as plt
import numpy as np


def calculate_item_length(item):
    """Calculate the total character length of an item."""
    length = 0
    length += len(str(item.get("problem", "")))
    length += len(str(item.get("tests", "")))
    # Add other fields if they exist
    for key, value in item.items():
        if key not in ["problem", "tests"]:
            length += len(str(value))
    return length


def download_in_chunks(dataset_name: str, chunk_size: int = 1000, configs: list = None, use_test_split: bool = True):
    """
    Download dataset in chunks and analyze lengths.
    
    Args:
        dataset_name: Name of the HuggingFace dataset
        chunk_size: Number of items per chunk
        configs: List of config names to load (e.g., ['codeforces', 'lcbv5', 'primeintellect', 'taco'])
        use_test_split: If True, load from 'test' split; otherwise 'train'
    
    Returns:
        List of all items and list of their lengths
    """
    if configs is None:
        configs = ['codeforces', 'lcbv5', 'primeintellect', 'taco']
    
    all_items = []
    all_lengths = []
    
    split_name = "test" if use_test_split else "train"
    
    for config in configs:
        print(f"\n[INFO] Loading dataset {dataset_name} (config: {config}, split: {split_name}) from HuggingFace...")
        # Load from specified split
        try:
            dataset = load_dataset(dataset_name, config, split=split_name)
            total_size = len(dataset)
            print(f"[INFO] Config '{config}' dataset size: {total_size}")
        except ValueError as e:
            print(f"[WARNING] Split '{split_name}' not found for config '{config}': {e}")
            print(f"[WARNING] Skipping config '{config}'...")
            continue
        
        num_chunks = (total_size + chunk_size - 1) // chunk_size
        
        for chunk_idx in range(num_chunks):
            start_idx = chunk_idx * chunk_size
            end_idx = min(start_idx + chunk_size, total_size)
            
            print(f"[INFO] Processing chunk {chunk_idx + 1}/{num_chunks} (items {start_idx}-{end_idx})...")
            
            for idx in range(start_idx, end_idx):
                item = dataset[idx]
                item_dict = dict(item)
                all_items.append(item_dict)
                
                # Calculate length
                length = calculate_item_length(item_dict)
                all_lengths.append(length)
            
            if (chunk_idx + 1) % 5 == 0:
                print(f"[INFO] Processed {chunk_idx + 1}/{num_chunks} chunks for config '{config}'...")
    
    print(f"\n[INFO] Total items from all configs: {len(all_items)}")
    return all_items, all_lengths


def analyze_and_plot_lengths(lengths, output_path="data/deepcoder_length_analysis.png"):
    """Analyze and plot the distribution of item lengths."""
    lengths_array = np.array(lengths)
    
    print("\n[LENGTH ANALYSIS]")
    print(f"  Total items: {len(lengths)}")
    print(f"  Mean length: {lengths_array.mean():.2f}")
    print(f"  Median length: {np.median(lengths_array):.2f}")
    print(f"  Min length: {lengths_array.min()}")
    print(f"  Max length: {lengths_array.max()}")
    print(f"  Std deviation: {lengths_array.std():.2f}")
    
    # Percentiles
    percentiles = [50, 75, 90, 95, 99, 99.5, 99.9]
    print("\n[PERCENTILES]")
    for p in percentiles:
        value = np.percentile(lengths_array, p)
        count_above = np.sum(lengths_array > value)
        print(f"  {p}th percentile: {value:.2f} (items above: {count_above})")
    
    # Create plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: Full histogram
    axes[0, 0].hist(lengths, bins=100, edgecolor='black', alpha=0.7)
    axes[0, 0].set_xlabel('Item Length (characters)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Distribution of Item Lengths (Full Range)')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Histogram up to 99th percentile
    p99 = np.percentile(lengths_array, 99)
    filtered_lengths = lengths_array[lengths_array <= p99]
    axes[0, 1].hist(filtered_lengths, bins=100, edgecolor='black', alpha=0.7, color='green')
    axes[0, 1].set_xlabel('Item Length (characters)')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title(f'Distribution of Item Lengths (up to 99th percentile: {p99:.0f})')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Box plot
    axes[1, 0].boxplot(lengths, vert=True)
    axes[1, 0].set_ylabel('Item Length (characters)')
    axes[1, 0].set_title('Box Plot of Item Lengths')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Top extreme values
    top_n = 50
    top_indices = np.argsort(lengths_array)[-top_n:]
    top_lengths = lengths_array[top_indices]
    axes[1, 1].bar(range(top_n), sorted(top_lengths, reverse=True), color='red', alpha=0.7)
    axes[1, 1].set_xlabel(f'Rank (Top {top_n} longest items)')
    axes[1, 1].set_ylabel('Item Length (characters)')
    axes[1, 1].set_title(f'Top {top_n} Longest Items')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n[INFO] Length analysis plot saved to {output_path}")
    
    return lengths_array


def filter_extreme_lengths(items, lengths, max_length_percentile=99.0):
    """
    Filter out items that are extremely long.
    
    Args:
        items: List of all items
        lengths: List of item lengths
        max_length_percentile: Percentile threshold for filtering
    
    Returns:
        Filtered items and their lengths
    """
    lengths_array = np.array(lengths)
    threshold = np.percentile(lengths_array, max_length_percentile)
    
    filtered_items = []
    filtered_lengths = []
    removed_count = 0
    
    for item, length in zip(items, lengths):
        if length <= threshold:
            filtered_items.append(item)
            filtered_lengths.append(length)
        else:
            removed_count += 1
    
    print(f"\n[FILTERING]")
    print(f"  Threshold (>{max_length_percentile}th percentile): {threshold:.2f} characters")
    print(f"  Items kept: {len(filtered_items)}")
    print(f"  Items removed: {removed_count}")
    print(f"  Removal rate: {removed_count/len(items)*100:.2f}%")
    
    return filtered_items, filtered_lengths


def format_and_save_dataset(
    items,
    output_path: str,
    dataset_name: str = "dataset"
):
    """
    Format items and save to JSONL.
    
    Args:
        items: List of filtered items
        output_path: Path to save JSONL file
        dataset_name: Name for logging purposes
    """
    print(f"\n[FORMATTING {dataset_name.upper()}]")
    print(f"  Total samples: {len(items)}")
    
    # Process data
    formatted_data = []
    for idx, item in enumerate(items):
        formatted_data.append({
            "id": idx,
            "instruction": item.get("problem", ""),
            "tests": item.get("tests", ""),
            "category": "DeepCoder"
        })
        
        if (idx + 1) % 5000 == 0:
            print(f"[INFO] Formatted {idx + 1}/{len(items)} samples...")
    
    # Write data
    print(f"\n[INFO] Writing {dataset_name} data to {output_path}...")
    write_jsonl(output_path, formatted_data)
    print(f"[INFO] Successfully saved {len(formatted_data)} samples")


def main():
    parser = argparse.ArgumentParser(
        description="Download, analyze, filter, and split DeepCoder-Preview-Dataset"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="agentica-org/DeepCoder-Preview-Dataset",
        help="HuggingFace dataset name"
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=1000,
        help="Number of items to process per chunk (default: 1000)"
    )
    parser.add_argument(
        "--configs",
        type=str,
        nargs='+',
        default=['codeforces', 'lcbv5', 'primeintellect', 'taco'],
        help="Dataset configs to load (default: all configs)"
    )
    parser.add_argument(
        "--max_length_percentile",
        type=float,
        default=98.0,
        help="Percentile threshold for filtering long items (default: 99.0)"
    )
    parser.add_argument(
        "--train_output",
        type=str,
        default="distill_folder_1217/train_dataset/deepcoder_train_dataset_v0.jsonl",
        help="Output path for training JSONL file"
    )
    parser.add_argument(
        "--test_output",
        type=str,
        default="distill_folder_1217/val_dataset/deepcoder_test_dataset_v0.jsonl",
        help="Output path for test JSONL file"
    )
    parser.add_argument(
        "--analysis_plot",
        type=str,
        default="data/deepcoder_length_analysis.png",
        help="Path to save length analysis plot"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    
    args = parser.parse_args()
    
    # Step 1: Download TRAIN split
    # Configs with train: lcbv5, primeintellect, taco
    print("="*80)
    print("STEP 1: DOWNLOADING TRAIN SPLIT")
    print("="*80)
    train_items, train_lengths = download_in_chunks(args.dataset, args.chunk_size, args.configs, use_test_split=False)
    
    # Step 2: Download TEST split
    # Configs with test: codeforces, lcbv5
    print("\n" + "="*80)
    print("STEP 2: DOWNLOADING TEST SPLIT")
    print("="*80)
    test_items, test_lengths = download_in_chunks(args.dataset, args.chunk_size, args.configs, use_test_split=True)
    
    # Step 3: Combine all data for filtering
    print("\n" + "="*80)
    print("STEP 3: COMBINING ALL DATA FOR ANALYSIS")
    print("="*80)
    
    # Tag items with their split
    for item in train_items:
        item['_original_split'] = 'train'
    for item in test_items:
        item['_original_split'] = 'test'
    
    all_items = train_items + test_items
    all_lengths = train_lengths + test_lengths
    print(f"  Total train items: {len(train_items)}")
    print(f"  Total test items: {len(test_items)}")
    print(f"  Combined total: {len(all_items)}")
    
    # Step 4: Analyze lengths
    print("\n" + "="*80)
    print("STEP 4: ANALYZING ITEM LENGTHS (ALL DATA)")
    print("="*80)
    analyze_and_plot_lengths(all_lengths, args.analysis_plot)
    
    # Step 5: Filter extreme lengths from ALL data
    print("\n" + "="*80)
    print("STEP 5: FILTERING EXTREME LENGTHS FROM ALL DATA")
    print("="*80)
    filtered_all_items, filtered_all_lengths = filter_extreme_lengths(
        all_items, 
        all_lengths, 
        args.max_length_percentile
    )
    
    # Step 6: Split filtered data back into train and test
    print("\n" + "="*80)
    print("STEP 6: SPLITTING FILTERED DATA BACK INTO TRAIN/TEST")
    print("="*80)
    
    filtered_train_items = [item for item in filtered_all_items if item.get('_original_split') == 'train']
    filtered_test_items = [item for item in filtered_all_items if item.get('_original_split') == 'test']
    
    # Remove the temporary tag
    for item in filtered_train_items:
        del item['_original_split']
    for item in filtered_test_items:
        del item['_original_split']
    
    # Count how many were filtered from each
    train_removed = len(train_items) - len(filtered_train_items)
    test_removed = len(test_items) - len(filtered_test_items)
    
    print(f"  Original train: {len(train_items)} -> Filtered: {len(filtered_train_items)} (removed: {train_removed})")
    print(f"  Original test: {len(test_items)} -> Filtered: {len(filtered_test_items)} (removed: {test_removed})")
    
    # Step 7: Format and save TRAIN
    print("\n" + "="*80)
    print("STEP 7: FORMATTING AND SAVING TRAIN DATASET")
    print("="*80)
    format_and_save_dataset(
        filtered_train_items,
        args.train_output,
        "train"
    )
    
    # Step 8: Format and save TEST
    print("\n" + "="*80)
    print("STEP 8: FORMATTING AND SAVING TEST DATASET")
    print("="*80)
    format_and_save_dataset(
        filtered_test_items,
        args.test_output,
        "test"
    )
    
    print("\n" + "="*80)
    print("COMPLETED SUCCESSFULLY!")
    print("="*80)
    print(f"Training data: {args.train_output} ({len(filtered_train_items)} samples)")
    print(f"Test data: {args.test_output} ({len(filtered_test_items)} samples)")
    print(f"Analysis plot: {args.analysis_plot}")


if __name__ == "__main__":
    main()

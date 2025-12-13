#!/usr/bin/env python3
"""
Convert JSONL distillation dataset to JSON format required by EasyDistill.
The input JSONL has format: {"id": ..., "instruction": ..., "category": ...}
The output JSON should be an array of objects with "instruction" field.

EasyDistill workflow:
1. Input: JSON file with [{"instruction": "..."}]
2. Inference: Teacher model generates responses
3. Output: JSON file with [{"instruction": "...", "output": "..."}]
4. Training: Student model learns from labeled data
"""

import json
import sys
from pathlib import Path

def convert_jsonl_to_json(input_jsonl_path, output_json_path):
    """
    Convert JSONL file to JSON array format for EasyDistill.
    
    Args:
        input_jsonl_path: Path to input JSONL file
        output_json_path: Path to output JSON file
    """
    data = []
    
    print(f"Reading from: {input_jsonl_path}")
    
    # Read JSONL file
    with open(input_jsonl_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            try:
                item = json.loads(line)
                # Extract only the instruction field
                if 'instruction' in item:
                    data.append({
                        "instruction": item['instruction']
                    })
                else:
                    print(f"Warning: Line {line_num} missing 'instruction' field")
            except json.JSONDecodeError as e:
                print(f"Error parsing line {line_num}: {e}")
                continue
    
    print(f"Processed {len(data)} instructions")
    
    # Write to JSON file
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print(f"Written to: {output_json_path}")
    print(f"Sample data (first 3 entries):")
    for i, item in enumerate(data[:3]):
        instruction = item['instruction'][:100]
        print(f"  {i+1}. {instruction}...")

def main():
    # Define base directory (relative to current directory)
    base_dir = Path("distill_folder/train_dataset")
    
    # List of dataset files to convert
    datasets = [
        "distilqwen_train_dataset_Code_generation_and_understanding_v0",
        "distilqwen_train_dataset_Creative_Generation_v0",
        "distilqwen_train_dataset_Instruction_Following_v0",
        "distilqwen_train_dataset_Knowledge_QA_v0",
        "distilqwen_train_dataset_Mathematics_v0",
        "mixed_train_dataset_v0"
    ]
    
    print("=" * 80)
    print("Converting JSONL files to JSON format for EasyDistill")
    print("=" * 80)
    print()
    
    converted_files = []
    
    for dataset_name in datasets:
        input_file = base_dir / f"{dataset_name}.jsonl"
        output_file = base_dir / f"{dataset_name}.json"
        
        if not input_file.exists():
            print(f"⚠ Skipping {dataset_name}: File not found")
            print()
            continue
        
        print(f"📁 Converting: {dataset_name}")
        print("-" * 80)
        
        try:
            convert_jsonl_to_json(input_file, output_file)
            converted_files.append(output_file)
            print(f"✓ Success!")
        except Exception as e:
            print(f"✗ Error: {e}")
        
        print()
    
    print("=" * 80)
    print(f"✓ Conversion complete! Converted {len(converted_files)} files")
    print("=" * 80)
    print()
    print("Next steps:")
    print("1. Choose a dataset JSON file for your config's 'instruction_path'")
    print("2. Run inference: python -m easydistill.kd.infer --config <config_file>")
    print("3. Teacher model will generate labels and save to 'labeled_path'")
    print("4. Run training: python -m easydistill.kd.train --config <config_file>")
    print()
    print("Available datasets:")
    for i, f in enumerate(converted_files, 1):
        print(f"  {i}. {f.name}")

if __name__ == "__main__":
    main()

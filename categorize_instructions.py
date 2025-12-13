#!/usr/bin/env python3
"""
Script to categorize instructions using a vLLM-hosted model.
Features:
- Start vLLM server with configurable GPUs
- Categorize instructions into predefined types
- Multi-threaded inference for speed
- Checkpoint/resume functionality
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from typing import List, Dict, Any
from utils import (
    start_vllm_server,
    start_vllm_server_with_gpus,
    stop_vllm_server,
    chat_completion,
    read_jsonl,
    write_jsonl,
    allocate_gpus
)


# Category definitions
CATEGORIES = [
    "Mathematics",
    "Code generation & understanding",
    "Knowledge-based QA",
    "Instruction following",
    "Creative generation"
]

# System prompt for categorization
SYSTEM_PROMPT = """You are an expert AI system designed to categorize instructions into specific types. Your task is to analyze the given instruction and classify it into ONE of the following categories:

1. **Mathematics**: Instructions involving mathematical problems, calculations, equations, proofs, or mathematical reasoning.

2. **Code generation & understanding**: Instructions related to programming, code writing, code explanation, debugging, algorithm design, or software development.

3. **Knowledge-based QA**: Instructions asking for factual information, explanations of concepts, historical facts, scientific knowledge, or general knowledge questions.

4. **Instruction following**: Instructions that require following specific formats, protocols, procedures, or step-by-step processes. Often includes role-playing scenarios or tasks requiring adherence to particular guidelines.

5. **Creative generation**: Instructions for creative writing, storytelling, poetry, artistic descriptions, brainstorming ideas, or generating imaginative content.

Analyze the instruction carefully and respond with ONLY the category name, exactly as written above. Do not provide explanations or additional text."""

USER_PROMPT_TEMPLATE = """Instruction to categorize:
"{instruction}"

Category:"""


def categorize_instruction(
    instruction: str,
    api_base: str,
    model_name: str,
    api_key: str = "xxx",
    max_retries: int = 3
) -> str:
    """
    Categorize a single instruction using the LLM.
    
    Args:
        instruction: The instruction text to categorize
        api_base: API base URL
        model_name: Model name
        api_key: API key
        max_retries: Maximum number of retry attempts
        
    Returns:
        Category name as string
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT_TEMPLATE.format(instruction=instruction)}
    ]
    
    for attempt in range(max_retries):
        try:
            response = chat_completion(
                api_base=api_base,
                model_name=model_name,
                messages=messages,
                max_tokens=50,
                temperature=0.0,
                api_key=api_key
            )
            
            # Clean up response
            category = response.strip()
            
            # Validate category
            if category in CATEGORIES:
                return category
            
            # Try to find a matching category (case-insensitive partial match)
            for cat in CATEGORIES:
                if cat.lower() in category.lower():
                    return cat
            
            # If no match, default to the first valid category or return as-is
            print(f"[WARNING] Unexpected category '{category}' for instruction: {instruction[:100]}...")
            return category
            
        except Exception as e:
            print(f"[ERROR] Attempt {attempt + 1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # Exponential backoff
            else:
                return "Error: Failed to categorize"
    
    return "Error: Failed to categorize"


def process_batch(
    items: List[Dict[str, Any]],
    api_base: str,
    model_name: str,
    api_key: str,
    num_threads: int
) -> List[Dict[str, Any]]:
    """
    Process a batch of items with multi-threading.
    
    Args:
        items: List of items to process
        api_base: API base URL
        model_name: Model name
        api_key: API key
        num_threads: Number of threads for parallel processing
        
    Returns:
        List of processed items with categories
    """
    results = []
    
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        # Submit all tasks
        future_to_item = {
            executor.submit(
                categorize_instruction,
                item["instruction"],
                api_base,
                model_name,
                api_key
            ): item
            for item in items
        }
        
        # Collect results as they complete
        for future in as_completed(future_to_item):
            item = future_to_item[future]
            try:
                category = future.result()
                result_item = item.copy()
                result_item["category"] = category
                results.append(result_item)
            except Exception as e:
                print(f"[ERROR] Failed to process item {item['id']}: {e}")
                result_item = item.copy()
                result_item["category"] = "Error: Exception occurred"
                results.append(result_item)
    
    return results


def load_processed_ids(output_path: str) -> set:
    """
    Load IDs of already processed items from the output file.
    
    Args:
        output_path: Path to the output JSONL file
        
    Returns:
        Set of processed IDs
    """
    processed_ids = set()
    
    if os.path.exists(output_path):
        print(f"[INFO] Loading existing output file for resume: {output_path}")
        try:
            for item in read_jsonl(output_path):
                processed_ids.add(item["id"])
        except Exception as e:
            print(f"[WARNING] Error reading output file: {e}")
    
    return processed_ids


def main():
    parser = argparse.ArgumentParser(
        description="Categorize instructions using vLLM-hosted model"
    )
    
    # Model and server arguments
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the model (local path or HuggingFace model ID)"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="default",
        help="Served model name (default: default)"
    )
    parser.add_argument(
        "--num_gpus",
        type=int,
        default=1,
        help="Number of GPUs to use (default: 1)"
    )
    parser.add_argument(
        "--gpu_ids",
        type=str,
        default=None,
        help="Comma-separated GPU IDs to use (e.g., '0,1,2'). If not specified, uses first num_gpus GPUs"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for vLLM server (default: 8000)"
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default="xxx",
        help="API key for authentication (default: xxx)"
    )
    
    # Data arguments
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input JSONL file with instructions"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output JSONL file with categorized instructions"
    )
    
    # Processing arguments
    parser.add_argument(
        "--num_threads",
        type=int,
        default=10,
        help="Number of threads for parallel inference (default: 10)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1000,
        help="Number of items to process before saving checkpoint (default: 1000)"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing output file if it exists"
    )
    parser.add_argument(
        "--skip_server_start",
        action="store_true",
        help="Skip starting vLLM server (assumes server is already running)"
    )
    
    args = parser.parse_args()
    
    # Start vLLM server
    process = None
    api_base = f"http://localhost:{args.port}"
    
    if not args.skip_server_start:
        print(f"[INFO] Starting vLLM server...")
        if args.gpu_ids:
            gpu_list = [int(x.strip()) for x in args.gpu_ids.split(",")]
            if len(gpu_list) != args.num_gpus:
                print(f"[WARNING] Number of GPU IDs ({len(gpu_list)}) doesn't match num_gpus ({args.num_gpus}). Using provided GPU IDs.")
                args.num_gpus = len(gpu_list)
            process = start_vllm_server_with_gpus(
                model_path=args.model_path,
                model_name=args.model_name,
                port=args.port,
                gpus=gpu_list
            )
        else:
            if args.num_gpus > 1:
                # Use allocate_gpus to automatically assign GPUs
                gpu_allocation = allocate_gpus(args.num_gpus, 1)
                process = start_vllm_server_with_gpus(
                    model_path=args.model_path,
                    model_name=args.model_name,
                    port=args.port,
                    gpus=gpu_allocation[0]
                )
            else:
                process = start_vllm_server(
                    model_path=args.model_path,
                    model_name=args.model_name,
                    port=args.port,
                    gpu=args.num_gpus
                )
    else:
        print(f"[INFO] Using existing vLLM server at {api_base}")
    
    try:
        # Load processed IDs if resuming
        processed_ids = set()
        if args.resume:
            processed_ids = load_processed_ids(args.output)
            print(f"[INFO] Found {len(processed_ids)} already processed items")
        
        # Load input data
        print(f"[INFO] Loading input data from {args.input}")
        all_items = list(read_jsonl(args.input))
        print(f"[INFO] Total items: {len(all_items)}")
        
        # Filter out already processed items
        items_to_process = [item for item in all_items if item["id"] not in processed_ids]
        print(f"[INFO] Items to process: {len(items_to_process)}")
        
        if len(items_to_process) == 0:
            print("[INFO] All items already processed!")
            return
        
        # Process in batches
        total_processed = 0
        write_lock = Lock()
        
        for i in range(0, len(items_to_process), args.batch_size):
            batch = items_to_process[i:i + args.batch_size]
            batch_num = i // args.batch_size + 1
            total_batches = (len(items_to_process) + args.batch_size - 1) // args.batch_size
            
            print(f"\n[INFO] Processing batch {batch_num}/{total_batches} ({len(batch)} items)...")
            start_time = time.time()
            
            # Process batch with multi-threading
            results = process_batch(
                items=batch,
                api_base=api_base,
                model_name=args.model_name,
                api_key=args.api_key,
                num_threads=args.num_threads
            )
            
            # Save results (append mode)
            with write_lock:
                write_jsonl(args.output, results, append=True)
            
            total_processed += len(results)
            elapsed_time = time.time() - start_time
            items_per_sec = len(results) / elapsed_time if elapsed_time > 0 else 0
            
            print(f"[INFO] Batch {batch_num} completed in {elapsed_time:.2f}s ({items_per_sec:.2f} items/s)")
            print(f"[INFO] Total progress: {total_processed + len(processed_ids)}/{len(all_items)} items")
            
            # Show category distribution for this batch
            category_counts = {}
            for result in results:
                cat = result.get("category", "Unknown")
                category_counts[cat] = category_counts.get(cat, 0) + 1
            print(f"[INFO] Batch category distribution: {category_counts}")
        
        print(f"\n[INFO] All processing completed! Total items processed: {total_processed}")
        print(f"[INFO] Results saved to: {args.output}")
        
        # Show final category distribution
        print("\n[INFO] Computing final category distribution...")
        all_results = list(read_jsonl(args.output))
        final_category_counts = {}
        for result in all_results:
            cat = result.get("category", "Unknown")
            final_category_counts[cat] = final_category_counts.get(cat, 0) + 1
        
        print("\n[INFO] Final Category Distribution:")
        for cat, count in sorted(final_category_counts.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / len(all_results)) * 100
            print(f"  {cat}: {count} ({percentage:.2f}%)")
        
    finally:
        # Stop vLLM server
        if process and not args.skip_server_start:
            print("\n[INFO] Stopping vLLM server...")
            stop_vllm_server(process)


if __name__ == "__main__":
    main()

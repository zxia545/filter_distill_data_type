#!/usr/bin/env python3
"""
Script to generate model outputs for evaluation datasets.
Features:
- Load models and generate outputs for different categories
- Support multiple categories and models
- Multi-threaded inference for speed
- Checkpoint/resume functionality
"""

import os
import sys
import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from typing import List, Dict, Any, Optional

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import (
    start_vllm_server_with_gpus,
    stop_vllm_server,
    chat_completion,
    read_jsonl,
    write_jsonl,
    allocate_gpus
)


# Category-specific prompts for generation
CATEGORY_PROMPTS = {
    "Code_generation_and_understanding": {
        "system": """You are an expert programming assistant. Your goal is to provide correct, efficient, and well-documented code solutions.
1. Always explain your reasoning briefly before writing code.
2. Wrap your code in markdown code blocks (e.g., ```python ... ```).
3. Ensure your code is self-contained and runnable where possible.
4. Handle edge cases and potential errors.""",
        "user_template": """{instruction}"""
    },
    "Creative_Generation": {
        "system": """You are a creative writing expert. Your goal is to generate engaging, original, and high-quality content.
1. Adapt your tone and style to match the user's request exactly.
2. Be imaginative but coherent.
3. Pay attention to literary devices and narrative structure if applicable.""",
        "user_template": """{instruction}"""
    },
    "Instruction_Following": {
        "system": """You are a precise instruction-following assistant. Your primary goal is to follow EVERY constraint and requirement in the user's prompt.
1. Pay close attention to formatting requirements (e.g., "output as JSON", "no explanations").
2. Do not add unnecessary conversational filler if asked to be concise.
3. Ensure all steps in a multi-step instruction are completed.""",
        "user_template": """{instruction}"""
    },
    "Knowledge_QA": {
        "system": """You are a knowledgeable and trustworthy assistant. Your goal is to provide accurate and comprehensive answers.
1. Base your answers on verified facts.
2. If a question is ambiguous, explain the different interpretations.
3. Structure your answer logically (e.g., using bullet points for lists).""",
        "user_template": """{instruction}"""
    },
    "Mathematics": {
        "system": """You are an expert mathematician. Your goal is to solve problems accurately and show your work.
1. Think step-by-step to ensure accuracy.
2. State your final answer clearly at the end.
3. Use LaTeX formatting for mathematical expressions where appropriate.""",
        "user_template": """{instruction}"""
    },
    "GSM8K": {
        "system": """You are an expert at solving grade school math problems.
1. Solve the problem step-by-step.
2. Show your reasoning clearly.
3. End your response with the final answer in the format: #### <Answer>
   Example: ... therefore the total is 10. #### 10""",
        "user_template": """{instruction}"""
    }
}


def generate_output(
    item: Dict[str, Any],
    api_base: str,
    model_name: str,
    category: str,
    api_key: str = "xxx",
    max_tokens: int = 2048,
    temperature: float = 0.7,
    max_retries: int = 3
) -> Dict[str, Any]:
    """
    Generate output for a single item using the LLM.
    
    Args:
        item: The item containing instruction to process
        api_base: API base URL
        model_name: Model name
        category: Category name for prompt selection
        api_key: API key
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        max_retries: Maximum number of retry attempts
        
    Returns:
        Item with generated output
    """
    instruction = item.get("instruction", "")
    
    # Get category-specific prompts
    if category not in CATEGORY_PROMPTS:
        raise ValueError(f"Unknown category: {category}")
    
    prompts = CATEGORY_PROMPTS[category]
    
    messages = [
        {"role": "system", "content": prompts["system"]},
        {"role": "user", "content": prompts["user_template"].format(instruction=instruction)}
    ]
    
    for attempt in range(max_retries):
        try:
            response = chat_completion(
                api_base=api_base,
                model_name=model_name,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                api_key=api_key
            )
            
            # Create result item
            result = item.copy()
            result["model_output"] = response.strip()
            return result
            
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"[WARNING] Attempt {attempt + 1} failed: {e}. Retrying...")
                time.sleep(2 ** attempt)
            else:
                print(f"[ERROR] Failed after {max_retries} attempts: {e}")
                result = item.copy()
                result["model_output"] = f"Error: {str(e)}"
                return result
    
    result = item.copy()
    result["model_output"] = "Error: Failed to generate"
    return result


def process_batch(
    items: List[Dict[str, Any]],
    api_base: str,
    model_name: str,
    category: str,
    api_key: str,
    max_tokens: int,
    temperature: float,
    num_threads: int
) -> List[Dict[str, Any]]:
    """
    Process a batch of items with multi-threading.
    
    Args:
        items: List of items to process
        api_base: API base URL
        model_name: Model name
        category: Category name
        api_key: API key
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        num_threads: Number of threads for parallel processing
        
    Returns:
        List of processed items with generated outputs
    """
    results = []
    lock = Lock()
    
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        future_to_item = {
            executor.submit(
                generate_output,
                item,
                api_base,
                model_name,
                category,
                api_key,
                max_tokens,
                temperature
            ): item
            for item in items
        }
        
        for future in as_completed(future_to_item):
            try:
                result = future.result()
                with lock:
                    results.append(result)
                    if len(results) % 10 == 0:
                        print(f"[INFO] Processed {len(results)}/{len(items)} items")
            except Exception as e:
                item = future_to_item[future]
                print(f"[ERROR] Failed to process item {item.get('id', 'unknown')}: {e}")
                result = item.copy()
                result["model_output"] = f"Error: {str(e)}"
                with lock:
                    results.append(result)
    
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
        try:
            for item in read_jsonl(output_path):
                if "id" in item:
                    processed_ids.add(item["id"])
        except Exception as e:
            print(f"[WARNING] Could not load processed IDs: {e}")
    
    return processed_ids


def main():
    parser = argparse.ArgumentParser(
        description="Generate model outputs for evaluation datasets"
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
        default=None,
        help="Served model name (default: use model folder name)"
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
        "--category",
        type=str,
        required=True,
        choices=list(CATEGORY_PROMPTS.keys()),
        help="Category to evaluate"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input JSONL file with test data"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs",
        help="Output directory for generated results (default: ./outputs)"
    )
    
    # Generation arguments
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=2048,
        help="Maximum tokens to generate (default: 2048)"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7)"
    )
    parser.add_argument(
        "--num_threads",
        type=int,
        default=10,
        help="Number of threads for parallel inference (default: 10)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=100,
        help="Number of items to process before saving checkpoint (default: 100)"
    )
    parser.add_argument(
        "--skip_server",
        action="store_true",
        help="Skip starting vLLM server (assume server is already running)"
    )
    
    args = parser.parse_args()
    
    # Set model name
    if args.model_name is None:
        args.model_name = os.path.basename(args.model_path.rstrip('/'))
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Determine output file path
    output_filename = f"{args.model_name}_{args.category}_outputs.jsonl"
    output_path = os.path.join(args.output_dir, output_filename)
    
    print(f"[INFO] Configuration:")
    print(f"  Model: {args.model_path}")
    print(f"  Model name: {args.model_name}")
    print(f"  Category: {args.category}")
    print(f"  Input: {args.input}")
    print(f"  Output: {output_path}")
    print(f"  GPUs: {args.num_gpus}")
    print(f"  Threads: {args.num_threads}")
    print(f"  Max tokens: {args.max_tokens}")
    print(f"  Temperature: {args.temperature}")
    
    # Start vLLM server
    server_process = None
    if not args.skip_server:
        try:
            print(f"[INFO] Starting vLLM server...")
            if args.gpu_ids:
                gpu_list = [int(g.strip()) for g in args.gpu_ids.split(',')]
            else:
                gpu_list = list(range(args.num_gpus))
            
            server_process = start_vllm_server_with_gpus(
                model_path=args.model_path,
                model_name=args.model_name,
                port=args.port,
                gpus=gpu_list
            )
            print(f"[INFO] Server started successfully on port {args.port}")
        except Exception as e:
            print(f"[ERROR] Failed to start server: {e}")
            return
    
    api_base = f"http://localhost:{args.port}"
    
    try:
        # Load test data
        print(f"[INFO] Loading test data from {args.input}")
        test_data = list(read_jsonl(args.input))
        print(f"[INFO] Loaded {len(test_data)} test items")
        
        # Load already processed IDs
        processed_ids = load_processed_ids(output_path)
        print(f"[INFO] Found {len(processed_ids)} already processed items")
        
        # Filter out already processed items
        remaining_data = [item for item in test_data if item.get("id") not in processed_ids]
        print(f"[INFO] {len(remaining_data)} items remaining to process")
        
        if not remaining_data:
            print("[INFO] All items already processed!")
            return
        
        # Process in batches
        total_batches = (len(remaining_data) + args.batch_size - 1) // args.batch_size
        
        for batch_idx in range(0, len(remaining_data), args.batch_size):
            batch = remaining_data[batch_idx:batch_idx + args.batch_size]
            batch_num = batch_idx // args.batch_size + 1
            
            print(f"\n[INFO] Processing batch {batch_num}/{total_batches} ({len(batch)} items)")
            
            # Process batch
            results = process_batch(
                items=batch,
                api_base=api_base,
                model_name=args.model_name,
                category=args.category,
                api_key=args.api_key,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                num_threads=args.num_threads
            )
            
            # Save results
            write_jsonl(output_path, results, append=True)
            print(f"[INFO] Saved batch {batch_num} results to {output_path}")
        
        print(f"\n[INFO] ✓ Generation completed!")
        print(f"[INFO] Total items processed: {len(remaining_data)}")
        print(f"[INFO] Output saved to: {output_path}")
        
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")
    except Exception as e:
        print(f"[ERROR] An error occurred: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Stop server
        if server_process:
            print("[INFO] Stopping vLLM server...")
            stop_vllm_server(server_process)
            print("[INFO] Server stopped")


if __name__ == "__main__":
    main()

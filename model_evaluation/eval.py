#!/usr/bin/env python3
"""
Script to evaluate model outputs against reference outputs.
Features:
- Load model outputs and reference data
- Use LLM-as-judge to evaluate outputs
- Support multiple evaluation criteria per category
- Multi-threaded evaluation for speed
- Output detailed scores and statistics
"""

import os
import sys
import argparse
import time
import json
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


# Category-specific evaluation prompts
EVALUATION_PROMPTS = {
    "Code_generation_and_understanding": {
        "system": """You are an expert code reviewer. Evaluate the model's code solution against the reference.
Score 0 to 5 based on the following rubric:
- 5: Perfect. The code is fully functional, efficient, readable, and handles edge cases. Matches or exceeds the reference.
- 4: Good. Functional and correct, but has minor style issues or slight inefficiencies.
- 3: Acceptable. Solves the main problem but has bugs in edge cases or poor code quality.
- 1: Poor. Contains logical errors or syntax errors that prevent execution.
- 0: Irrelevant. Does not address the prompt at all.

Output ONLY a JSON with a single score (0-5) and reasoning.
{
    "score": <0-5>,
    "reasoning": "<brief explanation>"
}""",
        "user_template": """**Instruction:**
{instruction}

**Reference Answer:**
{reference}

**Model Response:**
{model_output}

**Evaluation:**"""
    },
    "Creative_Generation": {
        "system": """You are a creative writing critic. Evaluate the model's response.
Score 0 to 5 based on the following rubric:
- 5: Exceptional. Highly creative, engaging, flows naturally, and follows ALL constraints perfectly.
- 4: Strong. Creative and coherent, follows constraints, but lacks a unique "spark".
- 3: Mediocre. Generic content, follows most constraints but misses tone or style.
- 1: Weak. Boring, repetitive, or misses key constraints.
- 0: Irrelevant. Does not follow instructions or is incoherent.

Output ONLY a JSON with a single score (0-5) and reasoning.
{
    "score": <0-5>,
    "reasoning": "<brief explanation>"
}""",
        "user_template": """**Instruction:**
{instruction}

**Reference Answer:**
{reference}

**Model Response:**
{model_output}

**Evaluation:**"""
    },
    "Instruction_Following": {
        "system": """You are an instruction-following evaluator. Check if the model followed ALL instructions.
Score 0 to 5 based on the following rubric:
- 5: Perfect. Follows every single instruction, constraint, and formatting requirement.
- 4: Good. Follows all main instructions but misses a very minor detail (e.g., punctuation).
- 3: Mixed. Follows the main task but ignores negative constraints or formatting rules.
- 1: Poor. Misses the main objective of the prompt.
- 0: Failure. Completely ignores instructions.

Output ONLY a JSON with a single score (0-5) and reasoning.
{
    "score": <0-5>,
    "reasoning": "<brief explanation>"
}""",
        "user_template": """**Instruction:**
{instruction}

**Reference Answer:**
{reference}

**Model Response:**
{model_output}

**Evaluation:**"""
    },
    "Knowledge_QA": {
        "system": """You are a fact-checker. Evaluate the accuracy of the model's answer.
Score 0 to 5 based on the following rubric:
- 5: Perfect. Factually accurate, comprehensive, and directly answers the question.
- 4: Good. Accurate but misses minor context or nuance present in the reference.
- 3: Acceptable. Partially accurate but contains minor errors or omissions.
- 1: Bad. Contains significant factual errors or hallucinations.
- 0: Wrong. Completely incorrect or irrelevant.

Output ONLY a JSON with a single score (0-5) and reasoning.
{
    "score": <0-5>,
    "reasoning": "<brief explanation>"
}""",
        "user_template": """**Question:**
{instruction}

**Reference Answer:**
{reference}

**Model Response:**
{model_output}

**Evaluation:**"""
    },
    "Mathematics": {
        "system": """You are a math grader. Check if the model's solution and final answer are correct.
Score 0 to 5 based on the following rubric:
- 5: Perfect. Correct final answer AND correct step-by-step reasoning.
- 4: Good. Correct final answer but reasoning is slightly unclear or skips a minor step.
- 3: Partial. Incorrect final answer due to a minor calculation error, but the method/reasoning is correct.
- 0: Wrong. Incorrect final answer and incorrect reasoning.

Output ONLY a JSON with a single score (0-5) and reasoning.
{
    "score": <0-5>,
    "reasoning": "<brief explanation>"
}""",
        "user_template": """**Problem:**
{instruction}

**Reference Solution:**
{reference}

**Model Response:**
{model_output}

**Evaluation:**"""
    },
    "GSM8K": {
        "system": """You are a math grader. Check if the model's final answer matches the reference.
The reference answer usually ends with "#### <Answer>".
Check if the model's answer matches this value.

Output ONLY a JSON with a score (1 for Correct, 0 for Incorrect) and reasoning.
{
    "score": <1 or 0>,
    "reasoning": "<brief explanation>"
}""",
        "user_template": """**Problem:**
{instruction}

**Reference Solution:**
{reference}

**Model Response:**
{model_output}

**Evaluation:**"""
    }
}


def parse_evaluation_response(response: str) -> Dict[str, Any]:
    """
    Parse the evaluation response and extract scores.
    
    Args:
        response: Raw response from the evaluation model
        
    Returns:
        Dictionary containing scores
    """
    try:
        # Try to find JSON in the response
        start_idx = response.find('{')
        end_idx = response.rfind('}') + 1
        
        if start_idx != -1 and end_idx > start_idx:
            json_str = response[start_idx:end_idx]
            scores = json.loads(json_str)
            return scores
        else:
            # If no JSON found, return error
            return {"error": "No JSON found in response", "raw_response": response}
    except json.JSONDecodeError as e:
        return {"error": f"JSON decode error: {str(e)}", "raw_response": response}
    except Exception as e:
        return {"error": f"Parse error: {str(e)}", "raw_response": response}


def evaluate_output(
    item: Dict[str, Any],
    api_base: str,
    model_name: str,
    category: str,
    api_key: str = "xxx",
    max_tokens: int = 1024,
    temperature: float = 0.3,
    max_retries: int = 3
) -> Dict[str, Any]:
    """
    Evaluate a single model output using LLM-as-judge.
    
    Args:
        item: Item containing instruction, reference, and model_output
        api_base: API base URL
        model_name: Model name (judge model)
        category: Category name for evaluation prompt selection
        api_key: API key
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature (lower for more consistent scoring)
        max_retries: Maximum number of retry attempts
        
    Returns:
        Item with evaluation scores
    """
    instruction = item.get("instruction", "")
    reference = item.get("output", "No reference provided")
    model_output = item.get("model_output", "")
    
    # Get category-specific prompts
    if category not in EVALUATION_PROMPTS:
        raise ValueError(f"Unknown category: {category}")
    
    prompts = EVALUATION_PROMPTS[category]
    
    messages = [
        {"role": "system", "content": prompts["system"]},
        {"role": "user", "content": prompts["user_template"].format(
            instruction=instruction,
            reference=reference,
            model_output=model_output
        )}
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
            
            # Parse evaluation scores
            scores = parse_evaluation_response(response)
            
            # Create result item
            result = item.copy()
            result["evaluation"] = scores
            result["judge_response"] = response
            return result
            
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"[WARNING] Attempt {attempt + 1} failed: {e}. Retrying...")
                time.sleep(2 ** attempt)
            else:
                print(f"[ERROR] Failed after {max_retries} attempts: {e}")
                result = item.copy()
                result["evaluation"] = {"error": f"Evaluation failed: {str(e)}"}
                result["judge_response"] = ""
                return result
    
    result = item.copy()
    result["evaluation"] = {"error": "Failed to evaluate"}
    result["judge_response"] = ""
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
        items: List of items to evaluate
        api_base: API base URL
        model_name: Model name (judge model)
        category: Category name
        api_key: API key
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        num_threads: Number of threads for parallel processing
        
    Returns:
        List of evaluated items with scores
    """
    results = []
    lock = Lock()
    
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        future_to_item = {
            executor.submit(
                evaluate_output,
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
                        print(f"[INFO] Evaluated {len(results)}/{len(items)} items")
            except Exception as e:
                item = future_to_item[future]
                print(f"[ERROR] Failed to evaluate item {item.get('id', 'unknown')}: {e}")
                result = item.copy()
                result["evaluation"] = {"error": f"Exception: {str(e)}"}
                result["judge_response"] = ""
                with lock:
                    results.append(result)
    
    return results


def compute_statistics(evaluated_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute statistics from evaluated data.
    
    Args:
        evaluated_data: List of evaluated items
        
    Returns:
        Dictionary containing statistics
    """
    stats = {
        "total_items": len(evaluated_data),
        "evaluated_items": 0,
        "failed_items": 0,
        "average_scores": {}
    }
    
    # Collect all scores
    score_lists = {}
    
    for item in evaluated_data:
        evaluation = item.get("evaluation", {})
        
        if "error" in evaluation:
            stats["failed_items"] += 1
            continue
        
        stats["evaluated_items"] += 1
        
        # Collect scores
        for key, value in evaluation.items():
            if key not in ["reasoning", "raw_response"]:
                if isinstance(value, (int, float)):
                    if key not in score_lists:
                        score_lists[key] = []
                    score_lists[key].append(value)
    
    # Compute averages
    for key, scores in score_lists.items():
        if scores:
            stats["average_scores"][key] = sum(scores) / len(scores)
    
    return stats


def load_processed_ids(output_path: str) -> set:
    """
    Load IDs of already evaluated items from the output file.
    
    Args:
        output_path: Path to the output JSONL file
        
    Returns:
        Set of processed IDs
    """
    processed_ids = set()
    
    if os.path.exists(output_path):
        try:
            for item in read_jsonl(output_path):
                if "id" in item and "evaluation" in item:
                    processed_ids.add(item["id"])
        except Exception as e:
            print(f"[WARNING] Could not load processed IDs: {e}")
    
    return processed_ids


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate model outputs using LLM-as-judge"
    )
    
    # Judge model and server arguments
    parser.add_argument(
        "--judge_model_path",
        type=str,
        required=True,
        help="Path to the judge model (local path or HuggingFace model ID)"
    )
    parser.add_argument(
        "--judge_model_name",
        type=str,
        default=None,
        help="Judge model name (default: use model folder name)"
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
        help="Comma-separated GPU IDs to use (e.g., '0,1,2')"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8001,
        help="Port for vLLM server (default: 8001)"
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
        choices=list(EVALUATION_PROMPTS.keys()),
        help="Category to evaluate"
    )
    parser.add_argument(
        "--model_output",
        type=str,
        required=True,
        help="Input JSONL file with model outputs (from gen.py)"
    )
    parser.add_argument(
        "--reference",
        type=str,
        default=None,
        help="Reference JSONL file (optional, if different from test data used in gen.py)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./eval_results",
        help="Output directory for evaluation results (default: ./eval_results)"
    )
    
    # Evaluation arguments
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=1024,
        help="Maximum tokens for judge response (default: 1024)"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.3,
        help="Sampling temperature for judge (default: 0.3, lower for consistency)"
    )
    parser.add_argument(
        "--num_threads",
        type=int,
        default=10,
        help="Number of threads for parallel evaluation (default: 10)"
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
    
    # Set judge model name
    if args.judge_model_name is None:
        args.judge_model_name = os.path.basename(args.judge_model_path.rstrip('/'))
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Determine output file path
    model_output_basename = os.path.basename(args.model_output).replace("_outputs.jsonl", "")
    output_filename = f"{model_output_basename}_eval.jsonl"
    output_path = os.path.join(args.output_dir, output_filename)
    stats_path = os.path.join(args.output_dir, f"{model_output_basename}_stats.json")
    
    print(f"[INFO] Configuration:")
    print(f"  Judge model: {args.judge_model_path}")
    print(f"  Judge name: {args.judge_model_name}")
    print(f"  Category: {args.category}")
    print(f"  Model outputs: {args.model_output}")
    print(f"  Output: {output_path}")
    print(f"  GPUs: {args.num_gpus}")
    print(f"  Threads: {args.num_threads}")
    
    # Start vLLM server for judge model
    server_process = None
    if not args.skip_server:
        try:
            print(f"[INFO] Starting vLLM server for judge model...")
            if args.gpu_ids:
                gpu_list = [int(g.strip()) for g in args.gpu_ids.split(',')]
            else:
                gpu_list = list(range(args.num_gpus))
            
            server_process = start_vllm_server_with_gpus(
                model_path=args.judge_model_path,
                model_name=args.judge_model_name,
                port=args.port,
                gpus=gpu_list
            )
            print(f"[INFO] Judge server started successfully on port {args.port}")
        except Exception as e:
            print(f"[ERROR] Failed to start judge server: {e}")
            return
    
    api_base = f"http://localhost:{args.port}"
    
    try:
        # Load model outputs
        print(f"[INFO] Loading model outputs from {args.model_output}")
        model_data = list(read_jsonl(args.model_output))
        print(f"[INFO] Loaded {len(model_data)} model outputs")
        
        # Load reference data if provided
        if args.reference:
            print(f"[INFO] Loading reference data from {args.reference}")
            reference_data = {item["id"]: item for item in read_jsonl(args.reference)}
            
            # Merge reference outputs into model data
            for item in model_data:
                item_id = item.get("id")
                if item_id in reference_data and "output" in reference_data[item_id]:
                    item["output"] = reference_data[item_id]["output"]
        
        # Load already evaluated IDs
        evaluated_ids = load_processed_ids(output_path)
        print(f"[INFO] Found {len(evaluated_ids)} already evaluated items")
        
        # Filter out already evaluated items
        remaining_data = [item for item in model_data if item.get("id") not in evaluated_ids]
        print(f"[INFO] {len(remaining_data)} items remaining to evaluate")
        
        if not remaining_data:
            print("[INFO] All items already evaluated!")
            
            # Compute and save statistics
            all_evaluated = list(read_jsonl(output_path))
            stats = compute_statistics(all_evaluated)
            
            with open(stats_path, 'w') as f:
                json.dump(stats, f, indent=2)
            
            print(f"\n[INFO] Statistics:")
            print(json.dumps(stats, indent=2))
            return
        
        # Process in batches
        total_batches = (len(remaining_data) + args.batch_size - 1) // args.batch_size
        
        for batch_idx in range(0, len(remaining_data), args.batch_size):
            batch = remaining_data[batch_idx:batch_idx + args.batch_size]
            batch_num = batch_idx // args.batch_size + 1
            
            print(f"\n[INFO] Evaluating batch {batch_num}/{total_batches} ({len(batch)} items)")
            
            # Evaluate batch
            results = process_batch(
                items=batch,
                api_base=api_base,
                model_name=args.judge_model_name,
                category=args.category,
                api_key=args.api_key,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                num_threads=args.num_threads
            )
            
            # Save results
            write_jsonl(output_path, results, append=True)
            print(f"[INFO] Saved batch {batch_num} results to {output_path}")
        
        # Compute and save statistics
        print(f"\n[INFO] Computing statistics...")
        all_evaluated = list(read_jsonl(output_path))
        stats = compute_statistics(all_evaluated)
        
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        
        print(f"\n[INFO] ✓ Evaluation completed!")
        print(f"[INFO] Total items evaluated: {len(remaining_data)}")
        print(f"[INFO] Results saved to: {output_path}")
        print(f"[INFO] Statistics saved to: {stats_path}")
        print(f"\n[INFO] Statistics:")
        print(json.dumps(stats, indent=2))
        
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")
    except Exception as e:
        print(f"[ERROR] An error occurred: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Stop server
        if server_process:
            print("[INFO] Stopping vLLM judge server...")
            stop_vllm_server(server_process)
            print("[INFO] Server stopped")


if __name__ == "__main__":
    main()

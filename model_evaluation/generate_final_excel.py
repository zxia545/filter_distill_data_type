#!/usr/bin/env python3
"""
Script to generate a comprehensive Excel report from evaluation results.
Features:
- Aggregate results across multiple models and categories
- Generate summary statistics and comparisons
- Create detailed Excel report with multiple sheets
"""

import os
import sys
import argparse
import json
import glob
from typing import List, Dict, Any, Optional
import pandas as pd

# Add parent directory to path to import utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import read_jsonl


def load_evaluation_results(eval_dir: str) -> Dict[str, Dict[str, Any]]:
    """
    Load all evaluation results from a directory.
    
    Args:
        eval_dir: Directory containing evaluation results
        
    Returns:
        Dictionary mapping (model_name, category) to evaluation data
    """
    results = {}
    
    # Find all evaluation files
    eval_files = glob.glob(os.path.join(eval_dir, "*_eval.jsonl"))
    
    for eval_file in eval_files:
        try:
            # Parse filename to extract model name and category
            basename = os.path.basename(eval_file)
            # Expected format: {model_name}_{category}_outputs_eval.jsonl
            parts = basename.replace("_eval.jsonl", "").split("_")
            
            # Try to find category in filename
            category = None
            for i, part in enumerate(parts):
                # Check if this part matches a known category pattern
                if "Code" in part or "Creative" in part or "Instruction" in part or \
                   "Knowledge" in part or "Mathematics" in part:
                    category = "_".join(parts[i:])
                    model_name = "_".join(parts[:i])
                    break
            
            if not category:
                # Fallback: assume last part is category
                category = parts[-1]
                model_name = "_".join(parts[:-1])
            
            # Remove "_outputs" suffix if present
            category = category.replace("_outputs", "")
            model_name = model_name.replace("_outputs", "")
            
            # Load evaluation data
            eval_data = list(read_jsonl(eval_file))
            
            # Load corresponding stats file
            stats_file = eval_file.replace("_eval.jsonl", "_stats.json")
            stats = {}
            if os.path.exists(stats_file):
                with open(stats_file, 'r') as f:
                    stats = json.load(f)
            
            results[(model_name, category)] = {
                "eval_data": eval_data,
                "stats": stats,
                "eval_file": eval_file
            }
            
            print(f"[INFO] Loaded: {model_name} - {category} ({len(eval_data)} items)")
            
        except Exception as e:
            print(f"[WARNING] Failed to load {eval_file}: {e}")
    
    return results


def create_summary_sheet(results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """
    Create a summary sheet (Leaderboard) with average scores for all models and categories.
    Rows: Models
    Columns: Categories (Values = Average Score)
    """
    # Collect all data
    data_records = []
    all_categories = set()
    
    # Group by model
    model_scores = {}
    
    for (model_name, category), data in results.items():
        stats = data["stats"]
        avg_scores = stats.get("average_scores", {})
        
        # Get the main score (we now use "score" or "overall" or "accuracy")
        # Priority: score > overall > accuracy > average of all keys
        score = 0
        if "score" in avg_scores:
            score = avg_scores["score"]
        elif "overall" in avg_scores:
            score = avg_scores["overall"]
        elif "accuracy" in avg_scores:
            score = avg_scores["accuracy"]
        elif avg_scores:
            score = sum(avg_scores.values()) / len(avg_scores)
            
        if model_name not in model_scores:
            model_scores[model_name] = {}
        
        # Format score based on category
        if category == "GSM8K":
            # For GSM8K, score is 0-1 (Accuracy), convert to percentage for display
            model_scores[model_name][category] = f"{round(score * 100, 1)}%"
        else:
            # For others, score is 0-5
            model_scores[model_name][category] = round(score, 2)
            
        all_categories.add(category)
    
    # Create DataFrame
    rows = []
    for model_name, scores in model_scores.items():
        row = {"Model": model_name}
        
        # Try to infer Teacher/Student from model name if it follows a pattern
        # e.g., "Teacher_Student_..."
        parts = model_name.split('_')
        if len(parts) >= 2:
            # This is a heuristic, user can adjust
            pass 
            
        for cat in sorted(all_categories):
            row[cat] = scores.get(cat, "-")
            
        # Calculate average across all categories (if available)
        # Note: We need to handle mixed scales (0-5 and 0-1) if we want a global average
        # For now, let's calculate normalized average (0-100 scale)
        valid_scores = []
        for cat, val in scores.items():
            if isinstance(val, (int, float)):
                # 0-5 scale -> normalize to 0-100
                valid_scores.append(val / 5.0 * 100)
            elif isinstance(val, str) and val.endswith('%'):
                # Percentage string -> parse
                try:
                    valid_scores.append(float(val.strip('%')))
                except:
                    pass
                    
        if valid_scores:
            row["Average (Norm)"] = round(sum(valid_scores) / len(valid_scores), 1)
        else:
            row["Average (Norm)"] = 0
            
        rows.append(row)
        
    df = pd.DataFrame(rows)
    
    # Sort by Average score descending
    if not df.empty and "Average (Norm)" in df.columns:
        df = df.sort_values("Average (Norm)", ascending=False)
        
    # Reorder columns: Model, Average, Cat1, Cat2...
    cols = ["Model", "Average (Norm)"] + sorted(list(all_categories))
    # Filter cols that exist
    cols = [c for c in cols if c in df.columns]
    df = df[cols]
    
    return df


def create_category_comparison_sheet(results: Dict[str, Dict[str, Any]], category: str) -> pd.DataFrame:
    """
    Create a comparison sheet for a specific category across all models.
    
    Args:
        results: Dictionary of evaluation results
        category: Category to compare
        
    Returns:
        DataFrame comparing models on this category
    """
    category_data = []
    
    for (model_name, cat), data in results.items():
        if cat == category:
            stats = data["stats"]
            
            row = {"Model": model_name}
            
            # Add average scores
            avg_scores = stats.get("average_scores", {})
            for score_name, score_value in avg_scores.items():
                row[score_name] = round(score_value, 2)
            
            # Add item counts
            row["Total Items"] = stats.get("total_items", 0)
            row["Evaluated"] = stats.get("evaluated_items", 0)
            
            category_data.append(row)
    
    df = pd.DataFrame(category_data)
    
    # Sort by overall score if available
    if not df.empty and "overall" in df.columns:
        df = df.sort_values("overall", ascending=False)
    
    return df


def create_detailed_sheet(results: Dict[str, Dict[str, Any]], 
                         model_name: str, 
                         category: str) -> pd.DataFrame:
    """
    Create a detailed sheet with individual item scores.
    
    Args:
        results: Dictionary of evaluation results
        model_name: Model name
        category: Category name
        
    Returns:
        DataFrame with detailed item-level results
    """
    key = (model_name, category)
    if key not in results:
        return pd.DataFrame()
    
    eval_data = results[key]["eval_data"]
    
    detailed_data = []
    
    for item in eval_data:
        row = {
            "ID": item.get("id", ""),
            "Instruction": item.get("instruction", "")[:100] + "...",  # Truncate for readability
        }
        
        # Add evaluation scores
        evaluation = item.get("evaluation", {})
        if "error" not in evaluation:
            for score_name, score_value in evaluation.items():
                if score_name not in ["reasoning", "raw_response"] and isinstance(score_value, (int, float)):
                    row[score_name] = score_value
            
            # Add reasoning (truncated)
            reasoning = evaluation.get("reasoning", "")
            if reasoning:
                row["Reasoning"] = reasoning[:200] + "..." if len(reasoning) > 200 else reasoning
        else:
            row["Error"] = evaluation.get("error", "Unknown error")
        
        detailed_data.append(row)
    
    df = pd.DataFrame(detailed_data)
    
    return df


def create_model_comparison_sheet(results: Dict[str, Dict[str, Any]], model_name: str) -> pd.DataFrame:
    """
    Create a comparison sheet for a specific model across all categories.
    
    Args:
        results: Dictionary of evaluation results
        model_name: Model name to compare
        
    Returns:
        DataFrame comparing categories for this model
    """
    model_data = []
    
    for (m_name, category), data in results.items():
        if m_name == model_name:
            stats = data["stats"]
            
            row = {"Category": category}
            
            # Add average scores
            avg_scores = stats.get("average_scores", {})
            for score_name, score_value in avg_scores.items():
                row[score_name] = round(score_value, 2)
            
            # Add item counts
            row["Total Items"] = stats.get("total_items", 0)
            row["Evaluated"] = stats.get("evaluated_items", 0)
            
            model_data.append(row)
    
    df = pd.DataFrame(model_data)
    
    # Sort by category
    if not df.empty:
        df = df.sort_values("Category")
    
    return df


def generate_excel_report(results: Dict[str, Dict[str, Any]], output_path: str):
    """
    Generate a comprehensive Excel report.
    
    Args:
        results: Dictionary of evaluation results
        output_path: Path to save the Excel file
    """
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        # 1. Summary sheet
        print("[INFO] Generating summary sheet...")
        summary_df = create_summary_sheet(results)
        if not summary_df.empty:
            summary_df.to_excel(writer, sheet_name="Summary", index=False)
        
        # 2. Category comparison sheets
        categories = set(cat for _, cat in results.keys())
        for category in sorted(categories):
            print(f"[INFO] Generating comparison sheet for {category}...")
            comp_df = create_category_comparison_sheet(results, category)
            if not comp_df.empty:
                sheet_name = category[:31]  # Excel sheet name limit
                comp_df.to_excel(writer, sheet_name=sheet_name, index=False)
        
        # 3. Model-specific sheets
        models = set(model for model, _ in results.keys())
        for model in sorted(models):
            print(f"[INFO] Generating sheet for model {model}...")
            model_df = create_model_comparison_sheet(results, model)
            if not model_df.empty:
                sheet_name = f"{model}_summary"[:31]
                model_df.to_excel(writer, sheet_name=sheet_name, index=False)
        
        # 4. Detailed sheets (optional, can be large)
        # Uncomment if you want detailed item-level results
        # for (model_name, category), data in results.items():
        #     print(f"[INFO] Generating detailed sheet for {model_name} - {category}...")
        #     detailed_df = create_detailed_sheet(results, model_name, category)
        #     if not detailed_df.empty:
        #         sheet_name = f"{model_name}_{category}_details"[:31]
        #         detailed_df.to_excel(writer, sheet_name=sheet_name, index=False)
    
    print(f"[INFO] Excel report saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate comprehensive Excel report from evaluation results"
    )
    
    parser.add_argument(
        "--eval_dir",
        type=str,
        default="./eval_results",
        help="Directory containing evaluation results (default: ./eval_results)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./evaluation_report.xlsx",
        help="Output Excel file path (default: ./evaluation_report.xlsx)"
    )
    parser.add_argument(
        "--include_details",
        action="store_true",
        help="Include detailed item-level sheets (can make file large)"
    )
    
    args = parser.parse_args()
    
    print(f"[INFO] Configuration:")
    print(f"  Evaluation directory: {args.eval_dir}")
    print(f"  Output file: {args.output}")
    
    # Check if evaluation directory exists
    if not os.path.exists(args.eval_dir):
        print(f"[ERROR] Evaluation directory not found: {args.eval_dir}")
        return
    
    # Load all evaluation results
    print(f"\n[INFO] Loading evaluation results from {args.eval_dir}...")
    results = load_evaluation_results(args.eval_dir)
    
    if not results:
        print("[ERROR] No evaluation results found!")
        return
    
    print(f"[INFO] Loaded {len(results)} evaluation result sets")
    
    # Generate Excel report
    print(f"\n[INFO] Generating Excel report...")
    generate_excel_report(results, args.output)
    
    print(f"\n[INFO] ✓ Report generation completed!")
    print(f"[INFO] Report saved to: {args.output}")
    
    # Print summary statistics
    print(f"\n[INFO] Summary:")
    models = set(model for model, _ in results.keys())
    categories = set(cat for _, cat in results.keys())
    print(f"  Total models: {len(models)}")
    print(f"  Total categories: {len(categories)}")
    print(f"  Models: {', '.join(sorted(models))}")
    print(f"  Categories: {', '.join(sorted(categories))}")


if __name__ == "__main__":
    main()

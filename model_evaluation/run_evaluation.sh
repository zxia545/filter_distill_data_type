#!/bin/bash

# Model Evaluation Pipeline Runner
# This script automates the entire evaluation process

set -e  # Exit on error

# ============================================================
# Configuration
# ============================================================

# Judge model for evaluation
JUDGE_MODEL="/path/to/judge/model"  # TODO: Update this path

# Validation data directory
VAL_DATA_DIR="../distill_folder/val_dataset"

# Output directories
OUTPUT_DIR="./outputs"
EVAL_DIR="./eval_results"

# GPU configuration
GEN_GPUS="0,1"      # GPUs for generation
EVAL_GPUS="2,3"     # GPUs for evaluation
NUM_GEN_GPUS=2
NUM_EVAL_GPUS=2

# Generation parameters
GEN_PORT=8000
GEN_THREADS=20
GEN_MAX_TOKENS=2048
GEN_TEMPERATURE=0.7

# Evaluation parameters
EVAL_PORT=8001
EVAL_THREADS=10
EVAL_MAX_TOKENS=1024
EVAL_TEMPERATURE=0.3

# ============================================================
# Models to evaluate
# Format: "path:name"
# ============================================================

MODELS=(
    # Add your models here
    # Example:
    # "/path/to/model1:model1_name"
    # "/path/to/model2:model2_name"
    # "/path/to/base_model:base_model"
)

# ============================================================
# Categories to test
# ============================================================

CATEGORIES=(
    "Code_generation_and_understanding"
    "Creative_Generation"
    "Instruction_Following"
    "Knowledge_QA"
    "Mathematics"
    "GSM8K"
)

# ============================================================
# Helper functions
# ============================================================

print_header() {
    echo ""
    echo "========================================"
    echo "$1"
    echo "========================================"
    echo ""
}

print_info() {
    echo "[INFO] $1"
}

print_error() {
    echo "[ERROR] $1" >&2
}

# ============================================================
# Validation
# ============================================================

print_header "Validating Configuration"

# Check if models are defined
if [ ${#MODELS[@]} -eq 0 ]; then
    print_error "No models defined! Please add models to the MODELS array."
    exit 1
fi

# Check if validation data directory exists
if [ ! -d "$VAL_DATA_DIR" ]; then
    print_error "Validation data directory not found: $VAL_DATA_DIR"
    exit 1
fi

# Create output directories
mkdir -p "$OUTPUT_DIR"
mkdir -p "$EVAL_DIR"

print_info "Configuration validated successfully"
print_info "Models to evaluate: ${#MODELS[@]}"
print_info "Categories to test: ${#CATEGORIES[@]}"
print_info "Total runs: $((${#MODELS[@]} * ${#CATEGORIES[@]}))"

# ============================================================
# Step 1: Generate outputs for all models and categories
# ============================================================

print_header "Step 1: Generating Model Outputs"

for model_info in "${MODELS[@]}"; do
    IFS=':' read -r model_path model_name <<< "$model_info"
    
    print_info "Processing model: $model_name"
    print_info "Model path: $model_path"
    
    for category in "${CATEGORIES[@]}"; do
        print_info "  Category: $category"
        
        # Determine input file
        input_file="$VAL_DATA_DIR/distilqwen_val_dataset_${category}_v0.jsonl"
        
        # Check if input file exists
        if [ ! -f "$input_file" ]; then
            print_error "  Input file not found: $input_file"
            continue
        fi
        
        # Check if output already exists
        output_file="$OUTPUT_DIR/${model_name}_${category}_outputs.jsonl"
        if [ -f "$output_file" ]; then
            print_info "  Output already exists, will resume if needed"
        fi
        
        # Run generation
        python gen.py \
            --model_path "$model_path" \
            --model_name "$model_name" \
            --category "$category" \
            --input "$input_file" \
            --output_dir "$OUTPUT_DIR" \
            --num_gpus "$NUM_GEN_GPUS" \
            --gpu_ids "$GEN_GPUS" \
            --port "$GEN_PORT" \
            --num_threads "$GEN_THREADS" \
            --max_tokens "$GEN_MAX_TOKENS" \
            --temperature "$GEN_TEMPERATURE"
        
        print_info "  ✓ Completed: $model_name - $category"
        
        # Wait a bit to ensure server is properly stopped
        sleep 5
    done
    
    print_info "✓ Completed all categories for: $model_name"
done

print_header "Step 1 Completed"

# ============================================================
# Step 2: Evaluate all outputs
# ============================================================

print_header "Step 2: Evaluating Outputs"

for model_info in "${MODELS[@]}"; do
    IFS=':' read -r model_path model_name <<< "$model_info"
    
    print_info "Evaluating model: $model_name"
    
    for category in "${CATEGORIES[@]}"; do
        output_file="$OUTPUT_DIR/${model_name}_${category}_outputs.jsonl"
        
        # Check if output file exists
        if [ ! -f "$output_file" ]; then
            print_error "  Output file not found: $output_file (skipping)"
            continue
        fi
        
        print_info "  Category: $category"
        
        # Check if evaluation already exists
        eval_file="$EVAL_DIR/${model_name}_${category}_outputs_eval.jsonl"
        if [ -f "$eval_file" ]; then
            print_info "  Evaluation already exists, will resume if needed"
        fi
        
        # Run evaluation
        python eval.py \
            --judge_model_path "$JUDGE_MODEL" \
            --category "$category" \
            --model_output "$output_file" \
            --output_dir "$EVAL_DIR" \
            --num_gpus "$NUM_EVAL_GPUS" \
            --gpu_ids "$EVAL_GPUS" \
            --port "$EVAL_PORT" \
            --num_threads "$EVAL_THREADS" \
            --max_tokens "$EVAL_MAX_TOKENS" \
            --temperature "$EVAL_TEMPERATURE"
        
        print_info "  ✓ Completed: $model_name - $category"
        
        # Wait a bit to ensure server is properly stopped
        sleep 5
    done
    
    print_info "✓ Completed all evaluations for: $model_name"
done

print_header "Step 2 Completed"

# ============================================================
# Step 3: Generate Excel report
# ============================================================

print_header "Step 3: Generating Excel Report"

# Generate timestamp for report filename
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
REPORT_FILE="./evaluation_report_${TIMESTAMP}.xlsx"

python generate_final_excel.py \
    --eval_dir "$EVAL_DIR" \
    --output "$REPORT_FILE"

print_info "✓ Report generated: $REPORT_FILE"

# ============================================================
# Summary
# ============================================================

print_header "Evaluation Pipeline Completed!"

print_info "Summary:"
print_info "  Models evaluated: ${#MODELS[@]}"
print_info "  Categories tested: ${#CATEGORIES[@]}"
print_info "  Total evaluations: $((${#MODELS[@]} * ${#CATEGORIES[@]}))"
print_info "  Outputs directory: $OUTPUT_DIR"
print_info "  Evaluation directory: $EVAL_DIR"
print_info "  Final report: $REPORT_FILE"

echo ""
echo "You can now review the results in:"
echo "  1. Individual eval files: $EVAL_DIR/*_eval.jsonl"
echo "  2. Statistics files: $EVAL_DIR/*_stats.json"
echo "  3. Excel report: $REPORT_FILE"
echo ""

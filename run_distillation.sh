#!/bin/bash

# Knowledge Distillation Quick Start Script
# 知识蒸馏快速启动脚本

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Paths
BASE_DIR="/home/zxia545/_Code/Research_repo/2025_1213_distill_project"
FILTER_DIR="${BASE_DIR}/filter_distill_data_type"
EASYDISTILL_DIR="${BASE_DIR}/easydistill"
CONFIG_FILE="${FILTER_DIR}/distill_folder/distil_configs/kd_black_box_local_code_gen.json"

echo -e "${BLUE}╔═══════════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║   Knowledge Distillation for Code Generation     ║${NC}"
echo -e "${BLUE}║              知识蒸馏 - 代码生成任务                ║${NC}"
echo -e "${BLUE}╚═══════════════════════════════════════════════════╝${NC}"
echo ""

# Function to print section headers
print_section() {
    echo -e "\n${GREEN}▶ $1${NC}\n"
}

# Function to print warnings
print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

# Function to print errors
print_error() {
    echo -e "${RED}✗ $1${NC}"
}

# Function to print success
print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

# Check if config file exists
if [ ! -f "$CONFIG_FILE" ]; then
    print_error "Config file not found: $CONFIG_FILE"
    exit 1
fi

print_section "Step 1: Data Format Conversion (数据格式转换)"
echo "Converting JSONL to JSON format..."

cd "$FILTER_DIR"

if [ -f "convert_jsonl_to_json.py" ]; then
    python convert_jsonl_to_json.py
    print_success "Data conversion completed!"
else
    print_error "Conversion script not found!"
    exit 1
fi

echo -e "\n${YELLOW}════════════════════════════════════════════════════${NC}"
echo -e "${YELLOW}Please choose an operation:${NC}"
echo -e "${YELLOW}请选择要执行的操作:${NC}"
echo -e "${YELLOW}════════════════════════════════════════════════════${NC}"
echo ""
echo "  1) Generate teacher responses (推理生成 - 使用教师模型生成回答)"
echo "  2) Train student model (训练学生模型)"
echo "  3) Full pipeline (完整流程: 推理 + 训练)"
echo "  4) Exit (退出)"
echo ""
read -p "Enter your choice (输入选项) [1-4]: " choice

case $choice in
    1)
        print_section "Step 2: Generate Teacher Responses (教师模型推理生成)"
        print_warning "This may take 2-4 hours depending on your GPU..."
        print_warning "根据GPU性能,这可能需要2-4小时..."
        
        cd "$EASYDISTILL_DIR"
        
        echo -e "\n${BLUE}Running inference with teacher model...${NC}"
        python -m easydistill.kd.infer --config "$CONFIG_FILE"
        
        if [ $? -eq 0 ]; then
            print_success "Teacher responses generated successfully!"
            print_success "Output saved to labeled_path in config"
            echo -e "\nNext step: Run training with option 2"
        else
            print_error "Inference failed!"
            exit 1
        fi
        ;;
        
    2)
        print_section "Step 3: Train Student Model (训练学生模型)"
        
        # Check if labeled data exists
        LABELED_FILE="${FILTER_DIR}/distill_folder/train_dataset/distilqwen_train_dataset_Code_generation_and_understanding_v0_labeled.json"
        
        if [ ! -f "$LABELED_FILE" ]; then
            print_error "Labeled data not found: $LABELED_FILE"
            print_warning "Please run option 1 first to generate teacher responses"
            exit 1
        fi
        
        print_warning "This may take 4-8 hours depending on your GPU..."
        print_warning "根据GPU性能,这可能需要4-8小时..."
        
        cd "$EASYDISTILL_DIR"
        
        echo -e "\n${BLUE}Training student model...${NC}"
        python -m easydistill.kd.train --config "$CONFIG_FILE"
        
        if [ $? -eq 0 ]; then
            print_success "Training completed successfully!"
            print_success "Model saved to output_dir in config"
        else
            print_error "Training failed!"
            exit 1
        fi
        ;;
        
    3)
        print_section "Full Pipeline: Inference + Training (完整流程)"
        print_warning "This will take 6-12 hours in total..."
        print_warning "总共可能需要6-12小时..."
        
        cd "$EASYDISTILL_DIR"
        
        # Step 1: Inference
        print_section "Phase 1/2: Generating teacher responses..."
        python -m easydistill.kd.infer --config "$CONFIG_FILE"
        
        if [ $? -ne 0 ]; then
            print_error "Inference failed!"
            exit 1
        fi
        
        print_success "Inference completed!"
        
        # Step 2: Training
        print_section "Phase 2/2: Training student model..."
        python -m easydistill.kd.train --config "$CONFIG_FILE"
        
        if [ $? -eq 0 ]; then
            print_success "Full pipeline completed successfully!"
            print_success "Distilled model is ready!"
        else
            print_error "Training failed!"
            exit 1
        fi
        ;;
        
    4)
        echo "Exiting..."
        exit 0
        ;;
        
    *)
        print_error "Invalid choice!"
        exit 1
        ;;
esac

echo ""
echo -e "${GREEN}╔═══════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║              Process Completed!                   ║${NC}"
echo -e "${GREEN}║                 流程完成!                          ║${NC}"
echo -e "${GREEN}╚═══════════════════════════════════════════════════╝${NC}"
echo ""
echo "For more details, check the README:"
echo "详细说明请查看README文件:"
echo "  ${FILTER_DIR}/distill_folder/README_KD_CODE_GEN.md"
echo ""

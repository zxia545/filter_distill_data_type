# Model Evaluation Pipeline

这是一个完整的模型评估pipeline，用于评估distilled模型在不同category上的表现。

## 文件结构

```
model_evaluation/
├── gen.py                      # 生成模型输出
├── eval.py                     # 评估模型输出
├── generate_final_excel.py     # 生成Excel汇总报告
├── README.md                   # 本文件
└── run_evaluation.sh           # 示例运行脚本
```

## Pipeline流程

### 1. 生成模型输出 (gen.py)

使用待测模型生成对测试数据的回答。

**功能特性：**
- 支持多GPU并行推理
- 多线程并发请求，提高速度
- 自动checkpoint，支持断点续传
- 为每个category使用专门设计的prompts

**使用示例：**

```bash
python gen.py \
  --model_path /path/to/your/model \
  --model_name my_model_v1 \
  --category Code_generation_and_understanding \
  --input ../distill_folder/val_dataset/distilqwen_val_dataset_Code_generation_and_understanding_v0.jsonl \
  --output_dir ./outputs \
  --num_gpus 2 \
  --gpu_ids "0,1" \
  --port 8000 \
  --num_threads 20 \
  --max_tokens 2048 \
  --temperature 0.7
```

**参数说明：**
- `--model_path`: 模型路径（本地路径或HuggingFace model ID）
- `--model_name`: 模型名称（用于输出文件命名）
- `--category`: 测试的category（必须是预定义的5个之一）
- `--input`: 测试数据JSONL文件
- `--output_dir`: 输出目录
- `--num_gpus`: 使用的GPU数量
- `--gpu_ids`: 指定GPU ID（可选）
- `--num_threads`: 并发线程数
- `--max_tokens`: 生成的最大token数
- `--temperature`: 采样温度

**支持的Categories：**
1. `Code_generation_and_understanding`
2. `Creative_Generation`
3. `Instruction_Following`
4. `Knowledge_QA`
5. `Mathematics`

**输出：**
生成的文件格式: `{model_name}_{category}_outputs.jsonl`

每条记录包含：
```json
{
  "id": 12345,
  "instruction": "原始问题",
  "category": "Code_generation_and_understanding",
  "output": "reference answer (如果有)",
  "model_output": "模型生成的答案"
}
```

### 2. 评估模型输出 (eval.py)

使用judge模型评估生成的输出质量。

**功能特性：**
- LLM-as-judge评估机制
- 每个category有专门的评估标准
- 多维度打分（correctness, completeness, clarity等）
- 支持断点续传
- 自动生成统计数据

**使用示例：**

```bash
python eval.py \
  --judge_model_path /path/to/judge/model \
  --judge_model_name judge_model \
  --category Code_generation_and_understanding \
  --model_output ./outputs/my_model_v1_Code_generation_and_understanding_outputs.jsonl \
  --output_dir ./eval_results \
  --num_gpus 2 \
  --gpu_ids "2,3" \
  --port 8001 \
  --num_threads 10 \
  --temperature 0.3
```

**参数说明：**
- `--judge_model_path`: judge模型路径
- `--judge_model_name`: judge模型名称
- `--category`: 评估的category
- `--model_output`: gen.py生成的输出文件
- `--reference`: （可选）如果reference和test data不同
- `--output_dir`: 评估结果输出目录
- `--temperature`: judge的采样温度（建议0.1-0.3，更稳定）

**评估标准：**

每个category有不同的评估维度：

**Code_generation_and_understanding:**
- Correctness (正确性)
- Completeness (完整性)
- Code Quality (代码质量)
- Explanation (解释清晰度)

**Creative_Generation:**
- Creativity (创造性)
- Coherence (连贯性)
- Engagement (吸引力)
- Task Adherence (任务遵守)

**Instruction_Following:**
- Instruction Adherence (指令遵守)
- Format Compliance (格式符合)
- Completeness (完整性)
- Accuracy (准确性)

**Knowledge_QA:**
- Accuracy (准确性)
- Completeness (完整性)
- Clarity (清晰度)
- Relevance (相关性)

**Mathematics:**
- Correctness (正确性)
- Method (方法)
- Explanation (解释)
- Final Answer (最终答案)

**输出：**
1. 评估结果文件: `{model_name}_{category}_outputs_eval.jsonl`
2. 统计数据文件: `{model_name}_{category}_outputs_stats.json`

评估结果示例：
```json
{
  "id": 12345,
  "instruction": "...",
  "model_output": "...",
  "evaluation": {
    "correctness": 9,
    "completeness": 8,
    "code_quality": 9,
    "explanation": 8,
    "overall": 8.5,
    "reasoning": "The solution is correct and well-explained..."
  }
}
```

### 3. 生成Excel报告 (generate_final_excel.py)

汇总所有评估结果，生成综合Excel报告。

**功能特性：**
- 自动发现所有评估结果
- 生成多个sheet：总体概览、category比较、模型比较等
- 支持跨模型、跨category的对比分析

**使用示例：**

```bash
python generate_final_excel.py \
  --eval_dir ./eval_results \
  --output ./evaluation_report.xlsx
```

**报告内容：**
1. **Summary Sheet**: 所有模型和categories的总览
2. **Category Sheets**: 每个category下不同模型的对比
3. **Model Sheets**: 每个模型在不同categories的表现
4. （可选）详细的item-level结果

## 完整工作流程

### 方式1: 单独运行

```bash
# 1. 生成输出（对每个模型和category）
python gen.py --model_path /path/to/model1 --category Code_generation_and_understanding --input ...
python gen.py --model_path /path/to/model1 --category Mathematics --input ...
python gen.py --model_path /path/to/model2 --category Code_generation_and_understanding --input ...

# 2. 评估输出
python eval.py --judge_model_path /path/to/judge --model_output ./outputs/model1_Code_generation_and_understanding_outputs.jsonl ...
python eval.py --judge_model_path /path/to/judge --model_output ./outputs/model1_Mathematics_outputs.jsonl ...

# 3. 生成报告
python generate_final_excel.py --eval_dir ./eval_results --output report.xlsx
```

### 方式2: 使用批处理脚本

创建一个批处理脚本 `run_evaluation.sh`：

```bash
#!/bin/bash

# Configuration
JUDGE_MODEL="/path/to/judge/model"
VAL_DATA_DIR="../distill_folder/val_dataset"
OUTPUT_DIR="./outputs"
EVAL_DIR="./eval_results"

# Models to evaluate
MODELS=(
    "/path/to/model1:model1_name"
    "/path/to/model2:model2_name"
    "/path/to/base_model:base_model_name"
)

# Categories to test
CATEGORIES=(
    "Code_generation_and_understanding"
    "Creative_Generation"
    "Instruction_Following"
    "Knowledge_QA"
    "Mathematics"
)

# Step 1: Generate outputs for all models and categories
echo "=== Step 1: Generating model outputs ==="
for model_info in "${MODELS[@]}"; do
    IFS=':' read -r model_path model_name <<< "$model_info"
    
    for category in "${CATEGORIES[@]}"; do
        echo "Processing: $model_name - $category"
        
        python gen.py \
            --model_path "$model_path" \
            --model_name "$model_name" \
            --category "$category" \
            --input "$VAL_DATA_DIR/distilqwen_val_dataset_${category}_v0.jsonl" \
            --output_dir "$OUTPUT_DIR" \
            --num_gpus 2 \
            --num_threads 20 \
            --port 8000
        
        # Stop server between models to free GPU memory
        sleep 5
    done
done

# Step 2: Evaluate all outputs
echo "=== Step 2: Evaluating outputs ==="
for model_info in "${MODELS[@]}"; do
    IFS=':' read -r model_path model_name <<< "$model_info"
    
    for category in "${CATEGORIES[@]}"; do
        output_file="$OUTPUT_DIR/${model_name}_${category}_outputs.jsonl"
        
        if [ -f "$output_file" ]; then
            echo "Evaluating: $model_name - $category"
            
            python eval.py \
                --judge_model_path "$JUDGE_MODEL" \
                --category "$category" \
                --model_output "$output_file" \
                --output_dir "$EVAL_DIR" \
                --num_gpus 2 \
                --num_threads 10 \
                --port 8001
            
            sleep 5
        fi
    done
done

# Step 3: Generate Excel report
echo "=== Step 3: Generating Excel report ==="
python generate_final_excel.py \
    --eval_dir "$EVAL_DIR" \
    --output "./evaluation_report_$(date +%Y%m%d_%H%M%S).xlsx"

echo "=== Evaluation pipeline completed! ==="
```

## 测试数据准备

确保测试数据格式正确：

```json
{
  "id": 12345,
  "instruction": "问题或任务描述",
  "category": "category_name",
  "output": "reference answer (可选，用于evaluation)"
}
```

如果测试数据没有 `output` 字段，评估时会提示 "No reference provided"，但仍然可以进行评估。

## 目录结构建议

```
model_evaluation/
├── outputs/                    # gen.py的输出
│   ├── model1_Code_generation_and_understanding_outputs.jsonl
│   ├── model1_Mathematics_outputs.jsonl
│   └── ...
├── eval_results/              # eval.py的输出
│   ├── model1_Code_generation_and_understanding_outputs_eval.jsonl
│   ├── model1_Code_generation_and_understanding_outputs_stats.json
│   └── ...
├── evaluation_report.xlsx     # 最终报告
└── ...
```

## 故障排查

### 1. 服务器启动失败
- 检查GPU是否可用: `nvidia-smi`
- 检查端口是否被占用: `lsof -i :8000`
- 检查CUDA_VISIBLE_DEVICES设置

### 2. 内存不足
- 减少 `--num_threads`
- 增加 `--batch_size` 来更频繁地保存结果
- 减少 `--num_gpus` 或使用更小的模型

### 3. 评估失败
- 检查judge模型是否正确加载
- 降低 `--temperature` 获得更稳定的输出
- 检查输入数据格式是否正确

### 4. 断点续传
所有脚本都支持断点续传。如果中断，直接重新运行相同命令即可继续。

## 依赖安装

```bash
pip install pandas openpyxl vllm openai
```

## 注意事项

1. **GPU资源管理**: gen和eval可以同时运行在不同GPU上
2. **并发控制**: `--num_threads` 不要设置过高，避免API rate limiting
3. **温度设置**: 
   - Generation: 0.7-1.0 (更有创造性)
   - Evaluation: 0.1-0.3 (更稳定一致)
4. **数据备份**: 定期备份outputs和eval_results目录

## 扩展

如果需要添加新的category：

1. 在 `gen.py` 的 `CATEGORY_PROMPTS` 中添加新category的prompts
2. 在 `eval.py` 的 `EVALUATION_PROMPTS` 中添加新category的评估标准
3. 更新 `--category` 参数的choices列表

## 示例输出

最终的Excel报告将包含：

```
Summary Sheet:
Model          | Category                  | Total Items | Evaluated | Overall Score
---------------|---------------------------|-------------|-----------|-------------
model1         | Code_generation           | 100         | 98        | 8.5
model1         | Mathematics               | 100         | 100       | 9.2
model2         | Code_generation           | 100         | 95        | 7.8
base_model     | Code_generation           | 100         | 100       | 8.9
...
```

每个category和model还会有详细的子维度分数。

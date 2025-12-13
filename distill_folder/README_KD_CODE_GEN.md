# Knowledge Distillation for Code Generation Dataset

本文档说明如何使用 EasyDistill 框架对 Code Generation 数据集进行黑盒知识蒸馏。

## 📋 数据集概览

- **数据集**: `distilqwen_train_dataset_Code_generation_and_understanding_v0.jsonl`
- **样本数**: 10,000 条
- **类别**: Code Generation and Understanding
- **数据格式**:
  ```json
  {
    "id": 87,
    "instruction": "q: I want to design an ERD for book managing system...",
    "category": "Code_generation_and_understanding"
  }
  ```

## 🔧 配置文件说明

配置文件位于: `distill_folder/distil_configs/kd_black_box_local_code_gen.json`

### 配置参数详解

#### 1. **job_type** (任务类型)
```json
"job_type": "kd_black_box_local"
```
- 使用本地黑盒蒸馏模式
- 不需要访问教师模型的内部权重和logits
- 只使用教师模型的输出响应

#### 2. **dataset** (数据集配置)
```json
"dataset": {
  "instruction_path": ".../distilqwen_train_dataset_Code_generation_and_understanding_v0.json",
  "labeled_path": ".../distilqwen_train_dataset_Code_generation_and_understanding_v0_labeled.json",
  "template": ".../chat_template/chat_template_kd.jinja",
  "seed": 42
}
```
- **instruction_path**: 输入数据路径(只包含instructions)
- **labeled_path**: 输出路径(包含教师模型生成的responses)
- **template**: Jinja2模板文件,定义prompt格式
- **seed**: 随机种子,确保可重复性

#### 3. **inference** (推理配置)
```json
"inference": {
  "enable_chunked_prefill": true,
  "seed": 777,
  "gpu_memory_utilization": 0.9,
  "temperature": 0.8,
  "trust_remote_code": true,
  "enforce_eager": false,
  "max_model_len": 8192,
  "max_new_tokens": 2048
}
```
- **gpu_memory_utilization**: GPU显存利用率 (0.9 = 90%)
- **temperature**: 生成温度 (0.8, 适中的创造性)
- **max_model_len**: 模型最大上下文长度 (8192 tokens)
- **max_new_tokens**: 最大生成token数 (2048, 适合代码生成)

💡 **针对代码生成任务的优化**:
- `max_model_len: 8192` - 代码问题通常较长
- `max_new_tokens: 2048` - 代码回答需要足够长度
- `temperature: 0.8` - 在准确性和多样性间平衡

#### 4. **models** (模型配置)
```json
"models": {
  "teacher": "Qwen/Qwen2.5-7B-Instruct",
  "student": "Qwen/Qwen2.5-0.5B-Instruct"
}
```
- **teacher**: 教师模型 (7B参数)
- **student**: 学生模型 (0.5B参数)
- 模型会从HuggingFace或本地路径加载

#### 5. **training** (训练配置)
```json
"training": {
  "output_dir": ".../results/code_gen_kd/",
  "num_train_epochs": 3,
  "per_device_train_batch_size": 2,
  "gradient_accumulation_steps": 8,
  "max_length": 2048,
  "save_steps": 500,
  "logging_steps": 10,
  "learning_rate": 2e-5,
  "weight_decay": 0.05,
  "warmup_ratio": 0.1,
  "lr_scheduler_type": "cosine"
}
```
- **有效batch size** = `per_device_train_batch_size` × `gradient_accumulation_steps` × `num_gpus`
  - 例如: 2 × 8 × 1 = 16
- **max_length**: 训练时的最大序列长度 (2048 适合代码)
- **save_steps**: 每500步保存一次checkpoint
- **learning_rate**: 2e-5 (适合蒸馏任务的学习率)

## 🚀 使用步骤

### Step 1: 数据格式转换

JSONL格式需要转换为JSON数组格式:

```bash
cd /home/zxia545/_Code/Research_repo/2025_1213_distill_project/filter_distill_data_type
python convert_jsonl_to_json.py
```

这会生成 `distilqwen_train_dataset_Code_generation_and_understanding_v0.json`

### Step 2: 使用教师模型生成响应

运行推理生成标注数据:

```bash
cd /home/zxia545/_Code/Research_repo/2025_1213_distill_project/easydistill

easydistill --config /home/zxia545/_Code/Research_repo/2025_1213_distill_project/filter_distill_data_type/distill_folder/distil_configs/kd_black_box_local_code_gen.json
```

或者使用Python直接调用:

```bash
python -m easydistill.kd.infer \
  --config /home/zxia545/_Code/Research_repo/2025_1213_distill_project/filter_distill_data_type/distill_folder/distil_configs/kd_black_box_local_code_gen.json
```

这一步会:
1. 加载教师模型 (Qwen2.5-7B-Instruct)
2. 读取instructions
3. 使用vLLM批量生成responses
4. 保存到 `labeled_path` 指定的文件

⏱️ **预计时间**: 
- 10,000条样本
- 使用单个GPU (如A100/H100)
- 约 2-4 小时

### Step 3: 训练学生模型

使用生成的标注数据训练学生模型:

```bash
python -m easydistill.kd.train \
  --config /home/zxia545/_Code/Research_repo/2025_1213_distill_project/filter_distill_data_type/distill_folder/distil_configs/kd_black_box_local_code_gen.json
```

训练过程:
- 读取labeled数据 (instruction + teacher response)
- 使用监督学习训练学生模型
- 定期保存checkpoints到 `output_dir`

⏱️ **预计时间**: 
- 3 epochs × 10,000 samples
- 使用单个GPU
- 约 4-8 小时

## 📂 文件结构

```
filter_distill_data_type/
├── distill_folder/
│   ├── distil_configs/
│   │   └── kd_black_box_local_code_gen.json  # 配置文件
│   ├── train_dataset/
│   │   ├── distilqwen_train_dataset_Code_generation_and_understanding_v0.jsonl  # 原始数据
│   │   ├── distilqwen_train_dataset_Code_generation_and_understanding_v0.json   # 转换后的数据
│   │   └── distilqwen_train_dataset_Code_generation_and_understanding_v0_labeled.json  # 生成的标注数据
│   └── results/
│       └── code_gen_kd/  # 训练输出目录
│           ├── checkpoint-500/
│           ├── checkpoint-1000/
│           └── ...
└── convert_jsonl_to_json.py  # 数据转换脚本
```

## 🎯 Chat Template 说明

使用的模板: `chat_template_kd.jinja`

模板内容:
```jinja
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
{{ message['content'] }}<|im_end|>
{% if add_generation_prompt %}
<|im_start|>assistant
{% endif %}
{% if add_output %}
<|im_start|>assistant
{{ message['output'] }}<|im_end|>
{% endif %}
```

这是Qwen系列模型的标准对话格式,包含:
- System prompt (定义助手角色)
- User message (用户的instruction)
- Assistant response (教师模型生成或学生模型学习的内容)

## ⚙️ 配置调优建议

### 对于不同硬件配置:

#### 🖥️ 单GPU (24GB VRAM, 如 RTX 4090)
```json
"inference": {
  "gpu_memory_utilization": 0.85,
  "max_model_len": 4096,
  "max_new_tokens": 1024
},
"training": {
  "per_device_train_batch_size": 1,
  "gradient_accumulation_steps": 16
}
```

#### 🖥️🖥️ 多GPU (2x A100 40GB)
```json
"inference": {
  "gpu_memory_utilization": 0.9,
  "max_model_len": 8192,
  "max_new_tokens": 2048
},
"training": {
  "per_device_train_batch_size": 4,
  "gradient_accumulation_steps": 4
}
```

#### 🖥️🖥️🖥️🖥️ 多GPU (4x H100 80GB)
```json
"inference": {
  "gpu_memory_utilization": 0.95,
  "max_model_len": 16384,
  "max_new_tokens": 4096
},
"training": {
  "per_device_train_batch_size": 8,
  "gradient_accumulation_steps": 2
}
```

### 对于不同任务特点:

#### 📝 短代码片段 (如bug fixing)
```json
"max_model_len": 4096,
"max_new_tokens": 512,
"max_length": 1024
```

#### 💻 完整程序 (如项目生成)
```json
"max_model_len": 16384,
"max_new_tokens": 4096,
"max_length": 4096
```

## 🔍 监控和验证

### 查看生成的标注数据
```bash
head -n 20 distill_folder/train_dataset/distilqwen_train_dataset_Code_generation_and_understanding_v0_labeled.json
```

### 检查训练日志
```bash
tail -f distill_folder/results/code_gen_kd/training.log
```

### 评估checkpoint
```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = "distill_folder/results/code_gen_kd/checkpoint-1000"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)

# 测试生成
instruction = "Write a Python function to calculate fibonacci numbers"
inputs = tokenizer(instruction, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=512)
print(tokenizer.decode(outputs[0]))
```

## ❓ 常见问题

### Q1: OOM (Out of Memory) 错误
**A**: 减小以下参数:
- `gpu_memory_utilization`: 0.9 → 0.75
- `max_model_len`: 8192 → 4096
- `per_device_train_batch_size`: 2 → 1

### Q2: 生成质量不佳
**A**: 调整推理参数:
- 降低 `temperature`: 0.8 → 0.6 (更确定性)
- 增加 `max_new_tokens` (如果回答被截断)

### Q3: 训练收敛慢
**A**: 
- 增加 `learning_rate`: 2e-5 → 5e-5
- 调整 `warmup_ratio`: 0.1 → 0.05
- 增加 `num_train_epochs`: 3 → 5

### Q4: 想使用API而非本地模型
**A**: 切换到 `kd_black_box_api` 模式,参考 `configs/kd_black_box_api.json`

## 📚 参考资源

- [EasyDistill GitHub](https://github.com/modelscope/easydistill)
- [EasyDistill Documentation](https://github.com/modelscope/easydistill/blob/main/README.md)
- [Qwen2.5 Models](https://huggingface.co/Qwen)
- [vLLM Documentation](https://docs.vllm.ai/)

## 📝 总结

完整的蒸馏流程:
1. ✅ 数据转换: JSONL → JSON
2. ✅ 推理生成: 使用教师模型生成responses
3. ✅ 模型训练: 学生模型学习教师模型的输出
4. ✅ 评估优化: 测试和调优蒸馏后的模型

**预计总时间**: 6-12小时 (取决于硬件)
**预计显存需求**: 24GB+ (推理) + 16GB+ (训练)
**预期效果**: 学生模型(0.5B)在代码生成任务上接近教师模型(7B)的性能

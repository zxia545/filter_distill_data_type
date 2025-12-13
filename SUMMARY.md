# 知识蒸馏配置总结

## ✅ 已完成的工作

### 1. 数据转换脚本
- **文件**: `convert_jsonl_to_json.py`
- **功能**: 将所有 JSONL 格式转换为 EasyDistill 所需的 JSON 格式
- **使用**: `python convert_jsonl_to_json.py` (在 filter_distill_data_type 目录下)
- **已转换**: 6 个数据集 (各 10,000 条样本)

### 2. KD 配置文件
- **文件**: `distill_folder/distil_configs/kd_black_box_local_code_gen.json`
- **类型**: 黑盒蒸馏 (本地运行)
- **所有路径**: 相对路径 (相对于 filter_distill_data_type/)

### 3. 文档
- **快速开始**: `QUICKSTART_DISTILL.md` - 三步运行指南
- **详细文档**: `distill_folder/README_KD_CODE_GEN.md` - 完整配置说明

## 📊 可用数据集

所有数据集均已转换为 JSON 格式，每个包含 10,000 条样本：

1. **Code_generation_and_understanding** - 代码生成与理解
2. **Creative_Generation** - 创意生成
3. **Instruction_Following** - 指令遵循
4. **Knowledge_QA** - 知识问答
5. **Mathematics** - 数学问题
6. **mixed_train_dataset** - 混合数据集

## 🔄 EasyDistill 工作流程解析

### 核心流程 (无需手动写 Prompt JSON)

```
1. Input JSON (instruction_path)
   ↓
   [{"instruction": "Write a Python function..."}, ...]
   
2. Teacher Model Inference (自动使用 template)
   ↓
   使用 chat_template_kd.jinja 自动构建对话格式
   
3. Output JSON (labeled_path)
   ↓
   [{"instruction": "...", "output": "def func():..."}, ...]
   
4. Student Model Training
   ↓
   学生模型学习 labeled_path 中的数据
```

### 关键代码逻辑 (easydistill/kd/infer.py)

```python
# 1. 读取 instructions (只需要 instruction 字段)
data_list = read_json_field(config["dataset"]["instruction_path"])

# 2. 使用 Jinja2 模板自动构建 prompts
for sample in data_list:
    message = {"role": "user", "content": sample}
    full_text = template.render(
        message=message,
        add_generation_prompt=True,
        add_output=False
    )
    
# 3. 教师模型生成 responses
outputs = llm.generate(prompts, sampling_params)

# 4. 保存为 labeled 数据
outcomes = [{'instruction': inst, 'output': resp} for inst, resp in zip(...)]
write_data_to_json_file(outcomes, config["dataset"]["labeled_path"])
```

## 📝 配置文件结构

```json
{
  "job_type": "kd_black_box_local",
  "dataset": {
    "instruction_path": "distill_folder/train_dataset/...v0.json",
    "labeled_path": "distill_folder/train_dataset/...v0_labeled.json",
    "template": "../easydistill/configs/chat_template/chat_template_kd.jinja"
  },
  "models": {
    "teacher": "Qwen/Qwen2.5-7B-Instruct",
    "student": "Qwen/Qwen2.5-0.5B-Instruct"
  }
}
```

**重点**: 
- ✅ 只需提供 `instruction_path` (包含 instructions 的 JSON)
- ✅ 指定 `labeled_path` (教师模型生成的输出保存位置)
- ✅ 框架自动使用 `template` 构建 prompts
- ❌ 不需要手动写 prompt JSON 文件

## 🎯 为什么不需要单独的 Prompt JSON?

### 传统方式 (需要手动写)
```json
[
  {
    "instruction": "Write a function",
    "prompt": "<|im_start|>system\nYou are helpful<|im_end|>\n<|im_start|>user\nWrite a function<|im_end|>"
  }
]
```

### EasyDistill 方式 (自动生成)
```json
// 输入: 只需要 instruction
[{"instruction": "Write a function"}]

// 框架自动使用 Jinja2 模板构建完整 prompt
// template: chat_template_kd.jinja
```

**优势**:
- ✅ 统一管理对话格式
- ✅ 适配不同模型的 chat template
- ✅ 避免重复劳动
- ✅ 更易维护和修改

## 🚀 运行命令

### 在 filter_distill_data_type 目录下:

```bash
# Step 1: 转换所有数据 (已完成 ✓)
python convert_jsonl_to_json.py

# Step 2: 选择数据集，修改配置文件的 instruction_path
# 例如: "distill_folder/train_dataset/distilqwen_train_dataset_Mathematics_v0.json"

# Step 3: 推理生成 (在 easydistill 目录)
cd ../easydistill
python -m easydistill.kd.infer \
  --config ../filter_distill_data_type/distill_folder/distil_configs/kd_black_box_local_code_gen.json

# Step 4: 训练学生模型 (在 easydistill 目录)
python -m easydistill.kd.train \
  --config ../filter_distill_data_type/distill_folder/distil_configs/kd_black_box_local_code_gen.json
```

## 🔧 针对不同数据集创建配置

配置中已针对代码生成任务优化:
- `max_model_len: 8192` - 代码问题通常较长
- `max_new_tokens: 2048` - 代码回答需要足够长度  
- `max_length: 2048` (训练) - 匹配生成长度
- `temperature: 0.8` - 在准确性和多样性间平衡

## 📁 文件清单

```
filter_distill_data_type/
├── convert_jsonl_to_json.py                    # 数据转换脚本
├── QUICKSTART_DISTILL.md                       # 快速开始指南
├── distill_folder/
│   ├── README_KD_CODE_GEN.md                  # 详细文档
│   ├── distil_configs/
│   │   └── kd_black_box_local_code_gen.json   # 配置文件 ⭐
│   ├── train_dataset/
│   │   ├── ...v0.jsonl                        # 原始数据
│   │   ├── ...v0.json                         # 转换后 (将生成)
│   │   └── ...v0_labeled.json                 # 标注后 (将生成)
│   └── results/
│       └── code_gen_kd/                       # 训练输出 (将生成)
```

## ✨ 下一步

1. **运行数据转换**: `python convert_jsonl_to_json.py`
2. **开始推理**: 切换到 easydistill 目录运行推理命令
3. **监控进度**: 查看生成的 labeled 文件
4. **训练模型**: 使用 labeled 数据训练学生模型

祝蒸馏顺利！🎉

# 快速开始 - 知识蒸馏

## 📋 前置条件

- 已安装 EasyDistill: `cd ../easydistill && python setup.py install`
- GPU 环境 (推荐 24GB+ 显存)
- 工作目录: `filter_distill_data_type/`

## 🚀 快速开始 (三步)

### Step 1: 转换数据格式 + 生成配置

```bash
cd filter_distill_data_type

# 转换所有 JSONL 数据为 JSON 格式
python convert_jsonl_to_json.py

# 为所有数据集生成配置文件
python generate_configs.py
```

✅ 已转换 6 个数据集，各 10,000 条样本
✅ 已生成 6 个配置文件（针对不同任务优化）

### Step 2: 选择数据集，运行推理

**可用数据集**:
1. **Code_generation_and_understanding** - 代码生成 (temp=0.8)
2. **Creative_Generation** - 创意生成 (temp=0.9)
3. **Instruction_Following** - 指令遵循 (temp=0.7)
4. **Knowledge_QA** - 知识问答 (temp=0.6)
5. **Mathematics** - 数学问题 (temp=0.5)
6. **mixed_train_dataset** - 混合数据集 (temp=0.8)

**运行推理** (以代码生成为例):

```bash
cd ../easydistill
python -m easydistill.kd.infer \
  --config ../filter_distill_data_type/distill_folder/distil_configs/kd_black_box_local_Code_generation_and_understanding.json
```

⏱️ 预计时间: 2-4 小时 (10,000 条样本)

### Step 3: 训练学生模型

```bash
python -m easydistill.kd.train \
  --config ../filter_distill_data_type/distill_folder/distil_configs/kd_black_box_local_Code_generation_and_understanding.json
```

⏱️ 预计时间: 4-8 小时 (3 epochs)

## 📊 可用数据集详情

| 数据集 | 类型 | 样本数 | Temperature | 配置文件 |
|--------|------|--------|-------------|----------|
| Code Generation | 代码生成 | 10,000 | 0.8 | kd_black_box_local_Code_generation_and_understanding.json |
| Creative Gen | 创意生成 | 10,000 | 0.9 | kd_black_box_local_Creative_Generation.json |
| Instruction | 指令遵循 | 10,000 | 0.7 | kd_black_box_local_Instruction_Following.json |
| Knowledge QA | 知识问答 | 10,000 | 0.6 | kd_black_box_local_Knowledge_QA.json |
| Mathematics | 数学问题 | 10,000 | 0.5 | kd_black_box_local_Mathematics.json |
| Mixed | 混合数据 | 10,000 | 0.8 | kd_black_box_local_mixed_train_dataset.json |

## 🔄 工作流程说明

### EasyDistill 自动化流程

```
输入 JSON (instruction_path)
  ↓
  [{"instruction": "Write a function..."}]
  
教师模型推理 (自动使用 template)
  ↓
  框架自动构建对话格式
  
输出 JSON (labeled_path)
  ↓
  [{"instruction": "...", "output": "def func():..."}]
  
学生模型训练
  ↓
  蒸馏后的小模型
```

**关键点**:
- ✅ 只需提供 `instruction_path` (instructions JSON)
- ✅ 指定 `labeled_path` (教师生成输出的保存位置)
- ✅ 框架自动使用 `template` 构建 prompts
- ❌ 无需手动写 prompt JSON

## 📁 文件结构

```
filter_distill_data_type/
├── convert_jsonl_to_json.py          # 数据转换脚本
├── generate_configs.py                # 配置生成脚本
├── QUICKSTART_DISTILL.md             # 本文档
├── SUMMARY.md                         # 详细说明
└── distill_folder/
    ├── distil_configs/                # 配置文件目录
    │   ├── kd_black_box_local_Code_generation_and_understanding.json
    │   ├── kd_black_box_local_Creative_Generation.json
    │   ├── kd_black_box_local_Instruction_Following.json
    │   ├── kd_black_box_local_Knowledge_QA.json
    │   ├── kd_black_box_local_Mathematics.json
    │   └── kd_black_box_local_mixed_train_dataset.json
    ├── train_dataset/                 # 数据集目录
    │   ├── *.jsonl                    # 原始数据
    │   ├── *.json                     # 转换后 (输入)
    │   └── *_labeled.json             # 标注后 (生成)
    └── results/                       # 训练输出
        └── */                         # 各数据集的结果
```

## ⚙️ 常见调整

### 显存不足 (OOM)

修改配置文件:

```json
"inference": {
  "gpu_memory_utilization": 0.75,  // 降低
  "max_model_len": 4096,            // 减小
  "max_new_tokens": 1024            // 减小
},
"training": {
  "per_device_train_batch_size": 1, // 减小
  "gradient_accumulation_steps": 16 // 增加
}
```

### 生成质量不佳

```json
"inference": {
  "temperature": 0.6  // 降低温度,更确定性
}
```

## 📊 预期结果

- **输入**: 10,000 条代码生成指令
- **输出**: 蒸馏后的 0.5B 模型
- **性能**: 接近 7B 教师模型在代码任务上的表现
- **大小**: 约 1GB (vs 教师模型 14GB)

## 🔍 检查输出

### 查看生成的标注数据

```bash
head -20 distill_folder/train_dataset/distilqwen_train_dataset_Code_generation_and_understanding_v0_labeled.json
```

### 查看训练日志

```bash
ls -lh distill_folder/results/code_gen_kd/
```

### 测试训练好的模型

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = "distill_folder/results/code_gen_kd/checkpoint-1000"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)

prompt = "Write a Python function to calculate fibonacci numbers"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=512)
print(tokenizer.decode(outputs[0]))
```

## 📚 更多信息

详细文档: `distill_folder/README_KD_CODE_GEN.md`

---

**总用时**: 约 6-12 小时
**总显存**: 24GB+ (推理) + 16GB+ (训练)

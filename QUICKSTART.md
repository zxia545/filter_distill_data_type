# Quick Start Guide

## Complete Pipeline Example

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Option A: Test with Sample Data

Create and test with a small sample:
```bash
# Create test data (10 samples)
python create_test_data.py

# Run categorization on test data
python categorize_instructions.py \
    --model_path "Qwen/Qwen2-7B-Instruct" \
    --input data/test_sample.jsonl \
    --output data/test_output.jsonl \
    --num_threads 5 \
    --batch_size 5
```

### 2. Option B: Full Pipeline with 200k Samples

Download and process the full dataset:

```bash
# Step 1: Download and sample 200k instructions
python download_dataset.py \
    --output data/distilqwen_200k.jsonl \
    --sample_size 200000

# Step 2: Categorize with your model (example with 2 GPUs)
python categorize_instructions.py \
    --model_path "Qwen/Qwen2-7B-Instruct" \
    --model_name "qwen2-7b" \
    --num_gpus 2 \
    --input data/distilqwen_200k.jsonl \
    --output data/distilqwen_200k_categorized.jsonl \
    --num_threads 10 \
    --batch_size 1000 \
    --resume
```

## Expected Output

The categorization script will:
1. Start vLLM server automatically
2. Process instructions in batches (with checkpoints)
3. Show progress and category distribution
4. Save results with category labels

Sample output:
```
[INFO] Starting vLLM server...
[INFO] vLLM server is up and running.
[INFO] Loading input data from data/test_sample.jsonl
[INFO] Total items: 10
[INFO] Items to process: 10

[INFO] Processing batch 1/1 (10 items)...
[INFO] Batch 1 completed in 5.23s (1.91 items/s)
[INFO] Total progress: 10/10 items
[INFO] Batch category distribution: {'Mathematics': 2, 'Code generation & understanding': 2, 'Knowledge-based QA': 2, 'Instruction following': 1, 'Creative generation': 2, 'Error: Failed to categorize': 1}

[INFO] Final Category Distribution:
  Mathematics: 2 (20.00%)
  Code generation & understanding: 2 (20.00%)
  Knowledge-based QA: 2 (20.00%)
  Creative generation: 2 (20.00%)
  Instruction following: 1 (10.00%)
  Error: Failed to categorize: 1 (10.00%)
```

## Processing Time Estimates

With typical hardware (A100 GPUs):
- Test sample (10 items): ~10 seconds
- 1,000 items: ~10 minutes
- 10,000 items: ~1.5 hours
- 200,000 items: ~30 hours

Use more threads and GPUs to speed up processing significantly.

## Tips for Long Runs

1. **Use screen or tmux** for long-running jobs:
```bash
screen -S categorization
python categorize_instructions.py ...
# Press Ctrl+A then D to detach
# screen -r categorization to reattach
```

2. **Monitor progress** from the output file:
```bash
wc -l data/distilqwen_200k_categorized.jsonl
```

3. **Check category distribution** anytime:
```bash
python -c "
import json
from collections import Counter
cats = [json.loads(line).get('category', 'Unknown') 
        for line in open('data/distilqwen_200k_categorized.jsonl')]
for cat, count in Counter(cats).most_common():
    print(f'{cat}: {count} ({count/len(cats)*100:.2f}%)')
"
```

## Customization

### Modify Categories

Edit the `CATEGORIES` list in `categorize_instructions.py`:
```python
CATEGORIES = [
    "Your Category 1",
    "Your Category 2",
    # ...
]
```

### Adjust System Prompt

Edit the `SYSTEM_PROMPT` in `categorize_instructions.py` to customize the categorization logic.

### Change Model Parameters

Modify the `categorize_instruction` function to adjust:
- `max_tokens`: Response length limit
- `temperature`: Randomness (0.0 = deterministic)
- Retry logic and error handling

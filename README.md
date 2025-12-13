# Instruction Categorization Pipeline

This project provides tools to download, sample, and categorize instructions from the DistilQwen_1M dataset using vLLM-hosted language models.

## Features

- **Dataset Download**: Download and sample instructions from HuggingFace's DistilQwen_1M dataset
- **vLLM Integration**: Automatic vLLM server management with configurable GPU allocation
- **Multi-threaded Inference**: Parallel processing for faster categorization
- **Checkpoint/Resume**: Save progress periodically and resume from interruptions
- **Category Classification**: Categorize instructions into 5 types:
  - Mathematics
  - Code generation & understanding
  - Knowledge-based QA
  - Instruction following
  - Creative generation

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure you have vLLM properly installed and configured for your GPU setup.

## Usage

### Step 1: Download and Sample Dataset

Download the DistilQwen_1M dataset and randomly sample 200k instructions:

```bash
python download_dataset.py \
    --output data/distilqwen_200k.jsonl \
    --sample_size 200000 \
    --seed 42
```

**Arguments:**
- `--output`: Output path for sampled JSONL file (default: `data/distilqwen_200k.jsonl`)
- `--sample_size`: Number of samples to extract (default: 200000)
- `--seed`: Random seed for reproducibility (default: 42)

### Step 2: Categorize Instructions

Run the categorization script with your model:

```bash
python categorize_instructions.py \
    --model_path "path/to/your/model" \
    --model_name "my-model" \
    --num_gpus 2 \
    --input data/distilqwen_200k.jsonl \
    --output data/distilqwen_200k_categorized.jsonl \
    --num_threads 10 \
    --batch_size 1000 \
    --resume
```

**Key Arguments:**

**Model & Server:**
- `--model_path`: Path to model (required) - local path or HuggingFace model ID
- `--model_name`: Served model name (default: "default")
- `--num_gpus`: Number of GPUs to use (default: 1)
- `--gpu_ids`: Specific GPU IDs to use, e.g., "0,1,2" (optional)
- `--port`: Port for vLLM server (default: 8000)
- `--api_key`: API key for authentication (default: "xxx")
- `--skip_server_start`: Skip starting vLLM (if server already running)

**Data:**
- `--input`: Input JSONL file with instructions (required)
- `--output`: Output JSONL file with categorized instructions (required)

**Processing:**
- `--num_threads`: Number of threads for parallel inference (default: 10)
- `--batch_size`: Items to process before saving checkpoint (default: 1000)
- `--resume`: Resume from existing output file if it exists

## Examples

### Basic Usage (Single GPU)

```bash
python categorize_instructions.py \
    --model_path "Qwen/Qwen2-7B-Instruct" \
    --input data/distilqwen_200k.jsonl \
    --output data/categorized_output.jsonl
```

### Multi-GPU with Custom Configuration

```bash
python categorize_instructions.py \
    --model_path "meta-llama/Llama-2-13b-chat-hf" \
    --model_name "llama2-13b" \
    --num_gpus 4 \
    --gpu_ids "0,1,2,3" \
    --port 8001 \
    --input data/distilqwen_200k.jsonl \
    --output data/categorized_output.jsonl \
    --num_threads 20 \
    --batch_size 500 \
    --resume
```

### Resume from Checkpoint

If the process is interrupted, simply run the same command with `--resume`:

```bash
python categorize_instructions.py \
    --model_path "Qwen/Qwen2-7B-Instruct" \
    --input data/distilqwen_200k.jsonl \
    --output data/categorized_output.jsonl \
    --resume
```

### Using Existing vLLM Server

If you already have a vLLM server running:

```bash
python categorize_instructions.py \
    --model_path "dummy" \
    --model_name "your-running-model" \
    --port 8000 \
    --skip_server_start \
    --input data/distilqwen_200k.jsonl \
    --output data/categorized_output.jsonl
```

## Output Format

The output JSONL file contains the original data plus a `category` field:

```json
{
  "id": 0,
  "instruction": "What is the square root of 144?",
  "output": "The square root of 144 is 12.",
  "category": "Mathematics"
}
```

## Performance Tips

1. **Multi-threading**: Increase `--num_threads` for faster processing (10-20 works well)
2. **Batch Size**: Larger batch sizes reduce checkpoint overhead but increase risk on failure
3. **GPU Allocation**: More GPUs = faster model inference but watch memory usage
4. **Resume**: Always use `--resume` to avoid reprocessing on interruptions

## Project Structure

```
.
├── download_dataset.py          # Dataset download and sampling script
├── categorize_instructions.py   # Main categorization script
├── utils.py                     # Utility functions (vLLM, JSONL, etc.)
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## Troubleshooting

**Issue**: vLLM server fails to start
- Check GPU availability with `nvidia-smi`
- Verify model path is correct
- Ensure port is not already in use

**Issue**: Out of memory errors
- Reduce `--num_threads`
- Use fewer GPUs with smaller batch sizes
- Check model size vs. available GPU memory

**Issue**: Categorization seems incorrect
- The system prompt in `categorize_instructions.py` can be customized
- Consider adjusting temperature (currently set to 0.0 for deterministic output)
- Try different models optimized for instruction following

## License

This project is provided as-is for research purposes.

#!/usr/bin/env python3
"""
Quick test script to create a small test dataset for verification.
"""

from utils import write_jsonl

# Create a small test dataset with diverse examples
test_data = [
    {
        "id": 0,
        "instruction": "What is the integral of x^2 from 0 to 1?",
        "output": "The integral of x^2 from 0 to 1 is 1/3."
    },
    {
        "id": 1,
        "instruction": "Write a Python function to calculate fibonacci numbers.",
        "output": "Here's a Python function to calculate fibonacci numbers..."
    },
    {
        "id": 2,
        "instruction": "What is the capital of France?",
        "output": "The capital of France is Paris."
    },
    {
        "id": 3,
        "instruction": "Write a short story about a robot learning to paint.",
        "output": "In a world of chrome and circuits..."
    },
    {
        "id": 4,
        "instruction": "为什么我们使用特定的蛋白质作为催化剂?",
        "output": "蛋白质作为催化剂具有以下优势..."
    },
    {
        "id": 5,
        "instruction": "Act as a Safety Officer. Outline the standard procedures for handling hazardous materials in 5 steps.",
        "output": "Step 1: Assess the material type and hazard level..."
    },
    {
        "id": 6,
        "instruction": "Solve the equation: 2x + 5 = 17",
        "output": "x = 6"
    },
    {
        "id": 7,
        "instruction": "Debug this JavaScript code: const arr = [1,2,3]; console.log(arr[5]);",
        "output": "The code will output 'undefined' because index 5 doesn't exist..."
    },
    {
        "id": 8,
        "instruction": "Explain how photosynthesis works in plants.",
        "output": "Photosynthesis is the process by which plants..."
    },
    {
        "id": 9,
        "instruction": "Write a poem about the ocean.",
        "output": "Waves crash upon the shore..."
    }
]

# Save test data
output_path = "data/test_sample.jsonl"
write_jsonl(output_path, test_data)
print(f"[INFO] Created test dataset with {len(test_data)} samples at: {output_path}")
print("\nSample instructions:")
for i, item in enumerate(test_data[:3], 1):
    print(f"{i}. {item['instruction'][:80]}...")

print("\n[INFO] You can now test the categorization with:")
print(f"python categorize_instructions.py --model_path YOUR_MODEL --input {output_path} --output data/test_output.jsonl --batch_size 5")

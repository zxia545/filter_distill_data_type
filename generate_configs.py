#!/usr/bin/env python3
"""
Generate KD config files for different datasets.
为不同数据集生成知识蒸馏配置文件
"""

import json
from pathlib import Path

# 基础配置模板
BASE_CONFIG = {
    "job_type": "kd_black_box_local",
    "dataset": {
        "template": "../easydistill/configs/chat_template/chat_template_kd.jinja",
        "seed": 42
    },
    "inference": {
        "enable_chunked_prefill": True,
        "seed": 777,
        "gpu_memory_utilization": 0.9,
        "temperature": 0.8,
        "trust_remote_code": True,
        "enforce_eager": False,
        "max_model_len": 8192,
        "max_new_tokens": 2048
    },
    "models": {
        "teacher": "Qwen/Qwen2.5-7B-Instruct",
        "student": "Qwen/Qwen2.5-0.5B-Instruct"
    },
    "training": {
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
}

# 数据集配置 (可根据任务特点调整参数)
DATASETS = {
    "Code_generation_and_understanding": {
        "name": "代码生成与理解",
        "inference": {
            "max_model_len": 8192,
            "max_new_tokens": 2048,
            "temperature": 0.8
        },
        "training": {
            "max_length": 2048,
            "learning_rate": 2e-5
        }
    },
    "Creative_Generation": {
        "name": "创意生成",
        "inference": {
            "max_model_len": 8192,
            "max_new_tokens": 3072,
            "temperature": 0.9  # 更高温度，更有创意
        },
        "training": {
            "max_length": 2048,
            "learning_rate": 2e-5
        }
    },
    "Instruction_Following": {
        "name": "指令遵循",
        "inference": {
            "max_model_len": 6144,
            "max_new_tokens": 2048,
            "temperature": 0.7
        },
        "training": {
            "max_length": 1536,
            "learning_rate": 2e-5
        }
    },
    "Knowledge_QA": {
        "name": "知识问答",
        "inference": {
            "max_model_len": 6144,
            "max_new_tokens": 1536,
            "temperature": 0.6  # 更低温度，更准确
        },
        "training": {
            "max_length": 1536,
            "learning_rate": 2e-5
        }
    },
    "Mathematics": {
        "name": "数学问题",
        "inference": {
            "max_model_len": 8192,
            "max_new_tokens": 2048,
            "temperature": 0.5  # 数学需要精确
        },
        "training": {
            "max_length": 2048,
            "learning_rate": 3e-5  # 稍高学习率
        }
    },
    "mixed_train_dataset": {
        "name": "混合数据集",
        "inference": {
            "max_model_len": 8192,
            "max_new_tokens": 2048,
            "temperature": 0.8
        },
        "training": {
            "max_length": 2048,
            "learning_rate": 2e-5
        }
    }
}

def generate_config(dataset_key, dataset_info):
    """生成单个数据集的配置文件"""
    config = BASE_CONFIG.copy()
    
    # 更新数据集特定的参数
    config["inference"].update(dataset_info["inference"])
    config["training"].update(dataset_info["training"])
    
    # 设置数据路径
    dataset_name = f"distilqwen_train_dataset_{dataset_key}_v0" if dataset_key != "mixed_train_dataset" else "mixed_train_dataset_v0"
    config["dataset"]["instruction_path"] = f"distill_folder/train_dataset/{dataset_name}.json"
    config["dataset"]["labeled_path"] = f"distill_folder/train_dataset/{dataset_name}_labeled.json"
    config["training"]["output_dir"] = f"distill_folder/results/{dataset_key}_kd/"
    
    return config

def main():
    config_dir = Path("distill_folder/distil_configs")
    config_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 80)
    print("生成知识蒸馏配置文件")
    print("=" * 80)
    print()
    
    generated_configs = []
    
    for dataset_key, dataset_info in DATASETS.items():
        config_name = f"kd_black_box_local_{dataset_key}.json"
        config_path = config_dir / config_name
        
        print(f"📝 生成配置: {config_name}")
        print(f"   数据集: {dataset_info['name']}")
        print(f"   温度: {dataset_info['inference']['temperature']}")
        print(f"   最大长度: {dataset_info['inference']['max_new_tokens']}")
        
        config = generate_config(dataset_key, dataset_info)
        
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        
        generated_configs.append(config_path)
        print(f"   ✓ 保存到: {config_path}")
        print()
    
    print("=" * 80)
    print(f"✓ 生成完成! 共 {len(generated_configs)} 个配置文件")
    print("=" * 80)
    print()
    print("使用方法:")
    print("1. 选择一个配置文件")
    print("2. 运行推理: cd ../easydistill && python -m easydistill.kd.infer --config <config_path>")
    print("3. 运行训练: python -m easydistill.kd.train --config <config_path>")
    print()
    print("配置文件列表:")
    for i, path in enumerate(generated_configs, 1):
        dataset_key = path.stem.replace("kd_black_box_local_", "")
        dataset_name = DATASETS[dataset_key]["name"]
        print(f"  {i}. {path.name:<60} ({dataset_name})")

if __name__ == "__main__":
    main()

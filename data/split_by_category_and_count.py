
import sys

sys.path.append("/home/v-huzhengyu/zhengyu_blob_home/tony_folder/2025_1213_distill_project/filter_distill_data_type")
from utils import read_jsonl, write_jsonl
file_name = "/home/v-huzhengyu/zhengyu_blob_home/tony_folder/2025_1213_distill_project/filter_distill_data_type/data/distilqwen_200k_categorized.jsonl"


# Mathematics
# Code generation & understanding
# Knowledge-based QA
# Instruction following
# Creative generation

category_covert_map = {
    "Mathematics": "Mathematics",
    "Code generation & understanding": "Code_generation_and_understanding",
    "Knowledge-based QA": "Knowledge_QA",
    "Instruction following": "Instruction_Following",
    "Creative generation": "Creative_Generation"
}
data = read_jsonl(file_name)

output_data_category = {}


for item in data:
    category = item["category"]
    if category not in output_data_category:
        output_data_category[category] = []
    item["category"] = category_covert_map[category]
    output_data_category[category].append(item)
    
    
for category, items in output_data_category.items():
    print(f"Category: {category}, Count: {len(items)}")
    
    output_path = f"/home/v-huzhengyu/zhengyu_blob_home/tony_folder/2025_1213_distill_project/filter_distill_data_type/data/distilqwen_200k_{category_covert_map[category]}_original_split_v0.jsonl"
    write_jsonl(output_path, items)

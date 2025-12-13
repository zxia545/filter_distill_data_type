import json
import sys

sys.path.append("/home/v-huzhengyu/zhengyu_blob_home/tony_folder/2025_1213_distill_project/filter_distill_data_type")
from utils import read_jsonl_as_list, write_jsonl

import os


file1 ="/home/v-huzhengyu/zhengyu_blob_home/tony_folder/2025_1213_distill_project/filter_distill_data_type/data/distilqwen_200k_Code_generation_and_understanding_original_split_v0.jsonl"
file2="/home/v-huzhengyu/zhengyu_blob_home/tony_folder/2025_1213_distill_project/filter_distill_data_type/data/distilqwen_200k_Creative_Generation_original_split_v0.jsonl"
file3="/home/v-huzhengyu/zhengyu_blob_home/tony_folder/2025_1213_distill_project/filter_distill_data_type/data/distilqwen_200k_Instruction_Following_original_split_v0.jsonl"
file4="/home/v-huzhengyu/zhengyu_blob_home/tony_folder/2025_1213_distill_project/filter_distill_data_type/data/distilqwen_200k_Knowledge_QA_original_split_v0.jsonl"
file5="/home/v-huzhengyu/zhengyu_blob_home/tony_folder/2025_1213_distill_project/filter_distill_data_type/data/distilqwen_200k_Mathematics_original_split_v0.jsonl"



# for each file we get the first 10000 items and save into new files as that for training dataset
# and we get 1000 items for validation dataset

# and finally we combine all the rest items into test dataset files but alsos 10000 items having balanced categories
# and also as validation dataset as well

def get_split_datasets(file_path, train_count=10000, val_count=1000):
    data = read_jsonl_as_list(file_path)
    train_data = data[:train_count]
    val_data = data[train_count:train_count+val_count]
    test_data = data[train_count+val_count:]
    return train_data, val_data, test_data

train1, val1, test1 = get_split_datasets(file1)
train2, val2, test2 = get_split_datasets(file2)
train3, val3, test3 = get_split_datasets(file3)
train4, val4, test4 = get_split_datasets(file4)
train5, val5, test5 = get_split_datasets(file5)

def get_first_percent_items(data, percent=0.2):
    count = int(len(data) * percent)
    return data[:count]
# get 20% of each categery for test dataset
mixed_train_dataset = get_first_percent_items(train1) + get_first_percent_items(train2) + get_first_percent_items(train3) + get_first_percent_items(train4) + get_first_percent_items(train5)
mixed_val_dataset = get_first_percent_items(val1) + get_first_percent_items(val2) + get_first_percent_items(val3) + get_first_percent_items(val4) + get_first_percent_items(val5)   
mixed_test_dataset = get_first_percent_items(test1) + get_first_percent_items(test2) + get_first_percent_items(test3) + get_first_percent_items(test4) + get_first_percent_items(test5)


output_folder = "/home/v-huzhengyu/zhengyu_blob_home/tony_folder/2025_1213_distill_project/filter_distill_data_type/distill_folder/train_dataset"


write_jsonl(os.path.join(output_folder, "mixed_train_dataset_v0.jsonl"), mixed_train_dataset)
write_jsonl(os.path.join(output_folder, "mixed_val_dataset_v0.jsonl"), mixed_val_dataset)

write_jsonl(os.path.join(output_folder, "distilqwen_train_dataset_Code_generation_and_understanding_v0.jsonl"), train1)
write_jsonl(os.path.join(output_folder, "distilqwen_train_dataset_Creative_Generation_v0.jsonl"), train2)
write_jsonl(os.path.join(output_folder, "distilqwen_train_dataset_Instruction_Following_v0.jsonl"), train3)
write_jsonl(os.path.join(output_folder, "distilqwen_train_dataset_Knowledge_QA_v0.jsonl"), train4)
write_jsonl(os.path.join(output_folder, "distilqwen_train_dataset_Mathematics_v0.jsonl"), train5)

write_jsonl(os.path.join(output_folder, "distilqwen_val_dataset_Code_generation_and_understanding_v0.jsonl"), val1)
write_jsonl(os.path.join(output_folder, "distilqwen_val_dataset_Creative_Generation_v0.jsonl"), val2)
write_jsonl(os.path.join(output_folder, "distilqwen_val_dataset_Instruction_Following_v0.jsonl"), val3)
write_jsonl(os.path.join(output_folder, "distilqwen_val_dataset_Knowledge_QA_v0.jsonl"), val4)
write_jsonl(os.path.join(output_folder, "distilqwen_val_dataset_Mathematics_v0.jsonl"), val5)   

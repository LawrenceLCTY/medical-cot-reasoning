import json
from tqdm import tqdm

# input_path = "/public/MCOT/data/medical_diff_vqa/medical_diff_vqa_700k.train.jsonl"
# input_path = "/public/MCOT/data/raw/VQA-RAD/trainset.pretty.json"
# input_path = "/public/MCOT/data/processed/PMC-VQA/test.json"
# input_path = "/public/MCOT/data/processed/SLAKE/train.json"
input_path = "/public/MCOT/data/processed/path-vqa/mcq_train.jsonl"
output_path = "/home/dgl/projects/Video-R1/LLaMA-Factory/data/path_vqa_mcq_train.json"  # output to current directory
images_home_dir = "/public/MCOT/data/processed/path-vqa/"
converted_data = []

# jsonl
with open(input_path, "r") as infile:
    for line in tqdm(infile):
        entry = json.loads(line)

#json
# with open(input_path, "r") as infile:
#     data = json.load(infile)
# for entry in tqdm(data):

        # #medical_diff_vqa
        # prompt = f"reference images: {"<image>\n" * entry["n_images_ref"]} current images:  {"<image>\n" * entry["n_images_cur"]}"
        # context = entry["text"].split("[[SEP]]")[0]
        # prompt += context
        # images = [images_home_dir + i for i in entry["images"]]
        # answer = entry["answer"]

        # # VQA-RAD 
        # if entry["answer_type"] != "CLOSED": # uncomment if creating closed-only dataset
        #     continue
        # prompt = "reference image: <image>\n"
        # context = " [" + entry["question_type"] + "]: " + entry["question"]
        # prompt += context
        # images = images_home_dir + entry["image_name"]
        # answer = entry["answer"]

        #PMC-VQA
        # prompt = entry["conversations"][0]["value"]
        # answer = entry["conversations"][1]["value"]
        # images = images_home_dir + entry["image"]

        #SLAKE
        # if entry["answer_type"] != "CLOSED" or entry["q_lang"] != "en": # uncomment if creating closed-english-only dataset
        #     continue
        # prompt = "reference image: <image>\n"
        # context = "[" + entry["content_type"] + "]: " + entry["question"]
        # prompt += context
        # images = images_home_dir + entry["img_name"]
        # answer = entry["answer"]
        
        #PATH-VQA-MCQ
        prompt = f"{entry["question"]}\n options: {entry["options"]}"
        answer = f"{entry["answer_label"]}: {entry["answer"]}"
        images = images_home_dir + entry["image"]

        # Structure in ShareGPT format
        sharegpt_entry = {
            "conversations": [
                {"from": "human", "value": str(prompt)},
                {"from": "gpt", "value": str(answer)}
            ],
            "images": images,
            "system": "Your task: 1. Think through the question step by step, enclose your reasoning process in <think>...</think> tags. 2. Then answer the question using a single word or phrase inside <answer>...</answer> tags. 3. No extra information or text outside of these tags.", #comment out if no sysprompt needed
        }
        converted_data.append(sharegpt_entry)

with open(output_path, "w") as outfile:
    json.dump(converted_data, outfile, indent=2)

print(f"✅ Conversion complete. Output written to {output_path}")

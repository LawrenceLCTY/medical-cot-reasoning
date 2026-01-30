import os
import json
from openai import OpenAI
from tqdm import tqdm
import time
from dotenv import load_dotenv
load_dotenv()

# --- CONFIG ---
input_file = "data/VQA_RAD_testset_closed_only.json"
output_file = "data/VQA_RAD_testset_closed_cot.json"
model_name = "qwen3-30b-a3b-thinking-2507" #基于Qwen3的思考模式开源模型，相较上一版本（通义千问3-30B-A3B）复杂推理类任务性能优秀，包括逻辑推理、数学、科学、代码类等具有一定难度的任务场景，指令遵循、文本理解、多语言翻译等能力显著提高

client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"), 
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1", 
)

SYSTEM_PROMPT = (
    "Your task: Given a medical question and its correct answer, "
    "generate reasoning in <think>...</think> tags and then provide the final answer "
    "in <answer>...</answer> tags. Only output these tags, nothing else."
)

def generate_cot(question, answer, retries=3):
    """Call Qwen-Plus to generate reasoning and wrap in <think>...<answer> tags."""
    prompt = (
        f"Question: {question}\n"
        f"Answer: {answer}\n\n"
        f"Generate reasoning and format exactly as:\n"
        f"<think>...</think><answer>...</answer>"
    )

    for attempt in range(retries):
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
            )
            return completion.choices[0].message.content.strip()
        except Exception as e:
            print(f"Error: {e}. Retrying ({attempt+1}/{retries})...")
            time.sleep(2)
    return f"<think>Reasoning unavailable</think><answer>{answer}</answer>"

def process_dataset():
    # Load the entire JSON array
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    output_data = []
    for sample in tqdm(data, desc="Processing"):
        human_msg = sample["conversations"][0]["value"]
        original_answer = sample["conversations"][1]["value"]

        cot_output = generate_cot(human_msg, original_answer)

        sharegpt_sample = {
            "conversations": [
                {"from": "system", "value": SYSTEM_PROMPT},
                {"from": "human", "value": human_msg},
                {"from": "gpt", "value": cot_output}
            ],
            "images": sample.get("images", None)
        }

        output_data.append(sharegpt_sample)

    # Save as JSON array
    with open(output_file, "w", encoding="utf-8") as f_out:
        json.dump(output_data, f_out, ensure_ascii=False, indent=2)

    print(f"Saved CoT ShareGPT dataset to {output_file}")

if __name__ == "__main__":
    process_dataset()
    print(f"Saved CoT ShareGPT dataset to {output_file}")

import os
import json
import pandas as pd

BASE_DIR = "/public/MCOT/outputs/LLaMa-Factory/models"
METRICS_TO_KEEP = ["eval_accuracy", "eval_loss", "eval_bleu-4", "eval_rouge-l", "eval_meteor"]

results = []

for model in os.listdir(BASE_DIR):
    model_path = os.path.join(BASE_DIR, model)
    if not os.path.isdir(model_path):
        continue

    for dataset in os.listdir(model_path):
        dataset_path = os.path.join(model_path, dataset)
        if not os.path.isdir(dataset_path):
            continue

        row = {"model": model, "dataset": dataset}

        for eval_type in ["test_accuracy", "test_bleu_rouge_meteor"]:
            result_file = os.path.join(dataset_path, eval_type, "all_results.json")
            if os.path.exists(result_file):
                with open(result_file) as f:
                    data = json.load(f)
                
                for metric in METRICS_TO_KEEP:
                    if metric in data:
                        # metric = metric.split("_")[1]
                        row[metric] = f"{data[metric]:.4f}"

        results.append(row)

# Create DataFrame
df = pd.DataFrame(results)
df = df.sort_values(by=["model", "dataset"]).reset_index(drop=True)
# Save combined results
output_csv = "combined_results.csv"
df.to_csv(output_csv, index=False)

print(f"✅ Combined results saved to {output_csv}")
print(df.head())

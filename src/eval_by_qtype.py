import json
import re
import os
from collections import defaultdict, Counter
from typing import Dict, Any
from tqdm import tqdm

GENERATED_PREDICTIONS_PATH = "/public/MCOT/outputs/LLaMa-Factory/models/qwen2_vl_2b/vqa_rad_closed_cot/test/checkpoint-618/generated_predictions.jsonl"
OUTPUT_PATH = "/public/MCOT/outputs/LLaMa-Factory/models/qwen2_vl_2b/vqa_rad_closed_cot/eval/checkpoint-618/eval_by_question_type.json"

def accuracy_reward(response: str, ground_truth: str) -> float:
    """Returns 1.0 if <answer> matches ground truth, else 0.0."""
    try:
        # Extract <answer>...</answer> from response
        content_match = re.search(r"<answer>(.*?)</answer>", response, re.IGNORECASE | re.DOTALL)
        given_answer = (
            content_match.group(1).strip().lower()
            if content_match
            else response.strip().lower()
        )

        # Extract ground truth <answer>...</answer>
        gt_match = re.search(r"<answer>(.*?)</answer>", ground_truth, re.IGNORECASE | re.DOTALL)
        correct_answer = (
            gt_match.group(1).strip().lower()
            if gt_match
            else ground_truth.strip().lower()
        )

        return 1.0 if given_answer == correct_answer else 0.0
    except Exception:
        return 0.0


def evaluate_predictions(jsonl_file: str, output_file: str):
    results = defaultdict(lambda: {"correct": 0, "total": 0, "preds": [], "labels": []})
    overall_preds, overall_labels = [], []

    with open(jsonl_file, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            # Extract question type
            match = re.search(r"<\|vision_end\|>\s*\n\s*\[([A-Z]+)\]", data["prompt"])
            question_type = match.group(1) if match else "UNKNOWN"

            pred = data["predict"]
            label = data["label"]

            acc = accuracy_reward(pred, label)

            # Extract answers for confusion/F1
            pred_answer = re.search(r"<answer>(.*?)</answer>", pred, re.IGNORECASE | re.DOTALL)
            pred_answer = pred_answer.group(1).strip().lower() if pred_answer else None

            label_answer = re.search(r"<answer>(.*?)</answer>", label, re.IGNORECASE | re.DOTALL)
            label_answer = label_answer.group(1).strip().lower() if label_answer else None

            if pred_answer is None or label_answer is None:
                continue

            results[question_type]["total"] += 1
            results[question_type]["correct"] += int(acc)
            results[question_type]["preds"].append(pred_answer)
            results[question_type]["labels"].append(label_answer)

            overall_preds.append(pred_answer)
            overall_labels.append(label_answer)

    # Compute metrics
    metrics: Dict[str, Any] = {}
    for qtype, stats in results.items():
        total = stats["total"]
        correct = stats["correct"]
        acc = correct / total if total > 0 else 0.0

        # Precision, recall, F1 for this type
        preds = stats["preds"]
        labels = stats["labels"]
        confusion = Counter((p, l) for p, l in zip(preds, labels))

        tp = sum(1 for p, l in zip(preds, labels) if p == l)
        fp = sum(1 for p, l in zip(preds, labels) if p != l)
        fn = fp  # since single-label classification

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        metrics[qtype] = {
            "accuracy": acc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "total": total,
            "correct": correct,
            # "confusion_matrix": {f"{p}-{l}": c for (p, l), c in confusion.items()},
        }

    # Overall metrics
    overall_correct = sum(stats["correct"] for stats in results.values())
    overall_total = sum(stats["total"] for stats in results.values())
    overall_acc = overall_correct / overall_total if overall_total > 0 else 0.0

    metrics["overall"] = {
        "accuracy": overall_acc,
        "total": overall_total,
        "correct": overall_correct,
    }

    # Save to JSON
    # print(metrics) #debug
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as out:
        json.dump(metrics, out, indent=2)

    print(f"Results saved to {output_file}")


if __name__ == "__main__":
    evaluate_predictions(GENERATED_PREDICTIONS_PATH, OUTPUT_PATH)

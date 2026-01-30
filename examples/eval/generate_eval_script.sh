#!/bin/bash

# To run all configs after generation:
# for cfg in ./generated_configs/*.yaml; do
#     llamafactory-cli train "$cfg"
# done

# Model-template mapping (model_name template_name)
MODELS_AND_TEMPLATES=(
    "medgemma_4b gemma3"
    "qwen2_vl_2b qwen2_vl"
    "qwen2_5_vl_7b qwen2_vl"
)

DATASETS=(
    "medical_diff_vqa.test"
    "pmc_vqa.test"
    "slake.test"
    "vqa_rad.test"
)

CUTOFF_LEN=2048
MAX_SAMPLES=1000
BATCH_SIZE=1
OVERWRITE_CACHE=true
PREPROCESSING_NUM_WORKERS=4

OUTPUT_BASE="/public/MCOT/outputs/LLaMa-Factory/models"
TENSORBOARD_BASE="/public/MCOT/outputs/LLaMa-Factory/tensorboard_logs"

CONFIG_DIR="/home/dgl/projects/Video-R1/LLaMA-Factory/examples/eval_append"
mkdir -p "$CONFIG_DIR"

for ENTRY in "${MODELS_AND_TEMPLATES[@]}"; do
    MODEL_NAME=$(echo "$ENTRY" | awk '{print $1}')
    TEMPLATE=$(echo "$ENTRY" | awk '{print $2}')

    for DATASET in "${DATASETS[@]}"; do
        DATASET_NAME=$(basename "$DATASET" .test)

#         # Accuracy config
#         ACC_CFG="$CONFIG_DIR/${MODEL_NAME}_${DATASET_NAME}_accuracy.yaml"
#         cat > "$ACC_CFG" <<EOF
# ### model
# model_name_or_path: $OUTPUT_BASE/$MODEL_NAME/$DATASET_NAME/train

# ### method
# stage: sft
# do_eval: true
# finetuning_type: full

# ### dataset
# eval_dataset: $DATASET
# template: $TEMPLATE
# cutoff_len: $CUTOFF_LEN
# max_samples: $MAX_SAMPLES
# overwrite_cache: $OVERWRITE_CACHE
# preprocessing_num_workers: $PREPROCESSING_NUM_WORKERS

# ### output
# output_dir: $OUTPUT_BASE/$MODEL_NAME/$DATASET_NAME/test_accuracy
# plot_loss: true
# overwrite_output_dir: true
# report_to: tensorboard
# logging_dir: $TENSORBOARD_BASE/$MODEL_NAME/$DATASET_NAME/test_accuracy

# ### eval
# per_device_eval_batch_size: $BATCH_SIZE
# ddp_timeout: 180000000
# compute_accuracy: true
# eval_steps: 1000
# metric_for_best_model: eval_accuracy
# greater_is_better: true
# EOF

        # BLEU/ROUGE config
        BLEU_CFG="$CONFIG_DIR/${MODEL_NAME}_${DATASET_NAME}_bleu_rouge_meteor.yaml"
        cat > "$BLEU_CFG" <<EOF
### model
model_name_or_path: $OUTPUT_BASE/$MODEL_NAME/$DATASET_NAME/train

### method
stage: sft
do_eval: true
finetuning_type: full

### dataset
eval_dataset: $DATASET
template: $TEMPLATE
cutoff_len: $CUTOFF_LEN
max_samples: $MAX_SAMPLES
overwrite_cache: $OVERWRITE_CACHE
preprocessing_num_workers: $PREPROCESSING_NUM_WORKERS

### output
output_dir: $OUTPUT_BASE/$MODEL_NAME/$DATASET_NAME/test_bleu_rouge_meteor
plot_loss: true
overwrite_output_dir: true
report_to: tensorboard
logging_dir: $TENSORBOARD_BASE/$MODEL_NAME/$DATASET_NAME/test_bleu_rouge_meteor

### eval
per_device_eval_batch_size: $BATCH_SIZE
ddp_timeout: 180000000
predict_with_generate: true
eval_steps: 1000
EOF

    done
done

echo "✅ Configs generated in $CONFIG_DIR"

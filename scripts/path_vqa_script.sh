#!/bin/bash

export CUDA_VISIBLE_DEVICES=4,7
cd /home/dgl/projects/Video-R1/LLaMA-Factory/

# #zero-shot
# for cfg in ./examples/cross_predict/*zero_shot_path_vqa*.yaml; do
#     echo "Running script: $cfg"
#     llamafactory-cli train "$cfg"
# done

llamafactory-cli train ./examples/train_closed/medvlthinker_3b_path_vqa_mcq.yaml || true
llamafactory-cli train ./examples/train_closed/medvlthinker_7b_path_vqa_mcq.yaml || true
llamafactory-cli train  ./examples/train_closed/qwen2_5_vl_3b_path_vqa_mcq.yaml || true
llamafactory-cli train  ./examples/train_closed/qwen2_5_vl_7b_path_vqa_mcq.yaml || true

#path-vqa predict
for cfg in ./examples/predict_closed/*path_vqa_mcq*.yaml; do
    echo "Running script: $cfg"
    llamafactory-cli train "$cfg"
done
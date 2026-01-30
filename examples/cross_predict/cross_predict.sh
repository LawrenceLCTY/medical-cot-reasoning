#!/bin/bash

export CUDA_VISIBLE_DEVICES=7
cd /home/dgl/projects/Video-R1/LLaMA-Factory/

for cfg in ./examples/cross_predict/*zero_shot_slake*.yaml; do
    echo "Running cross predict script: $cfg"
    llamafactory-cli train "$cfg"
done
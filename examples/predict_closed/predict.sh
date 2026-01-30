#!/bin/bash

export CUDA_VISIBLE_DEVICES=5,6
cd /home/dgl/projects/Video-R1/LLaMA-Factory/

for cfg in ./examples/cross_predict/*.yaml; do
    echo "Running cross predict script: $cfg"
    llamafactory-cli train "$cfg"
done
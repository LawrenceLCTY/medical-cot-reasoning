#!/bin/bash

export CUDA_VISIBLE_DEVICES=1,2
cd /home/dgl/projects/Video-R1/LLaMA-Factory/

for cfg in ./examples/eval/*.yaml; do
    echo "Running eval script: $cfg"
    llamafactory-cli train "$cfg"
done
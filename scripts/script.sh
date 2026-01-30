#!/bin/bash

export CUDA_VISIBLE_DEVICES=5,6
cd /home/dgl/projects/Video-R1/LLaMA-Factory/

#train
for cfg in ./examples/train_closed/*medgemma_27b*.yaml; do
    echo "Running train script: $cfg"
    llamafactory-cli train "$cfg" || true
done

#predict
for cfg in ./examples/predict_closed/*medgemma_27b*.yaml; do
    echo "Running prediction script: $cfg"
    llamafactory-cli train "$cfg" || true
done

#cross predict
for cfg in ./examples/cross_predict/*medgemma_27b*.yaml; do
    echo "Running cross predict script: $cfg"
    llamafactory-cli train "$cfg" || true
done

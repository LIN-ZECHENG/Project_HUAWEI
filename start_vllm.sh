#!/bin/bash

source /home/linzecheng/miniconda3/etc/profile.d/conda.sh
conda activate qwen3_vllm

CUDA_VISIBLE_DEVICES=0 vllm serve /home/linzecheng/model/Qwen3-VL-8B-Instruct \
    --served-model-name Qwen3-VL-8B-Instruct \
    --tensor-parallel-size 1 \
    --allowed-local-media-path / \
    --enforce-eager \
    --max-model-len 12288 \
    --gpu-memory-utilization 0.90 \
    --port 8001
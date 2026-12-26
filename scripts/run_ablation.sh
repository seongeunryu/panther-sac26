#!/bin/bash
# PANther vs. PANther-PKG vs. PANther-CPA
GPU=${1:-0}
DATASET=${2:-SEMEVAL}

mkdir -p logs
for MODEL in PANther PANther-PKG PANther-CPA; do
    python main.py --gpu_index $GPU --dataset $DATASET --model $MODEL \
        --kge CompoundE --embed_size 512 --k_folds 10 | tee logs/${DATASET}_${MODEL}.log
done

#!/bin/bash
# PANther on AllSides-S / AllSides-L
GPU=${1:-0}
DATASET=${2:-ALLSIDES-S}

python main.py --gpu_index $GPU --dataset $DATASET --model PANther \
    --kge CompoundE --embed_size 512 --num_layer 1 --num_head 4 \
    --batch_size 16 --learning_rate 1e-3 --weight_decay 5e-2 --num_epochs 50 --k_folds 10

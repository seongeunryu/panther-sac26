#!/bin/bash
# PANther on SemEval, 10-fold CV
GPU=${1:-0}
KGE=${2:-CompoundE}

python main.py --gpu_index $GPU --dataset SEMEVAL --model PANther \
    --kge $KGE --embed_size 512 --num_layer 1 --num_head 4 \
    --batch_size 16 --learning_rate 1e-3 --weight_decay 5e-2 --num_epochs 50 --k_folds 10

#!/bin/bash
# KGE for the party KGs
# usage: bash scripts/train_kge.sh [KGE] [DIM]
KGE=${1:-CompoundE}
DIM=${2:-512}

for PARTY in liberal conservative; do
    python -m kge.train --kg_dir kg/output/$PARTY --prefix $PARTY --out_dir ./pre-trained \
        --model $KGE --dim $DIM --gamma 12 --num_neg 128 --batch_size 512 --lr 1e-4 --max_steps 50000
done

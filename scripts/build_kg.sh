#!/bin/bash
# usage: bash scripts/build_kg.sh <liberal posts> <conservative posts>
python -m kg_construction.build_kg --input $1 --subreddit Liberal --out_dir kg/output/liberal
python -m kg_construction.build_kg --input $2 --subreddit Conservative --out_dir kg/output/conservative

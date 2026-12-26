# [SAC'26] PANther: Party-specific Attention-based Networks for Accurate Political Perspective Detection

This repository provides an implementation of *PANther* as described in the paper: [PANther: Party-specific Attention-based Networks for Accurate Political Perspective Detection](https://doi.org/10.1145/3748522.3780001) by Seongeun Ryu and Sang-Wook Kim, In The 41st ACM/SIGAPP Symposium on Applied Computing (SAC '26), March 23–27, 2026, Thessaloniki, Greece.

## The Overview of PANther

![The overview of PANther](./assets/PANther_overview.png)

## Available Dataset

1. [Reddit Dataset | Conservative and Liberal](https://drive.google.com/drive/folders/1RDSp2SoGgRFGybarVFUo6OPth8fiGjUC)
2. [YAGO Dataset | Papers With Code](https://paperswithcode.com/dataset/yago)

## Datasets

| Dataset | # of articles | Class distribution |
|:---:|:---:|:---:|
| SemEval | 645 | 407 / 238 |
| AllSides-S | 14.7k | 6.6k / 4.6k / 3.5k |
| AllSides-L | 719.2k | 112.4k / 202.9k / 99.6k / 62.6k / 241.5k |

## Political Knowledge Graphs

| | KCD | KG-liberal | KG-conservative |
|:---:|:---:|:---:|:---:|
| # of source posts | - | 203,654 | 224,281 |
| # of entities | 1,071 | 6,275 | 6,883 |
| # of relations | 10,703 | 32,492 | 36,254 |
| Political perspectives | Both | Liberal | Conservative |

## Code Structure

```
panther/            # model, data, training, cross validation
  models/           # cross-party attention, hierarchical encoder, PANther
kg_construction/    # political KG construction from Reddit posts
kge/                # KGE training (TransE, RotatE, HAKE, CompoundE)
scripts/            # run scripts
tests/
main.py
```

## Usage

```
pip install -r requirements.txt
```

Train and evaluate with 10-fold cross validation:

```
python main.py --dataset SEMEVAL --model PANther --kge CompoundE --embed_size 512
```

- `--model`: `PANther`, `PANther-PKG` (common KG only), `PANther-CPA` (concatenation instead of cross-party attention)
- `--dataset`: `SEMEVAL`, `ALLSIDES-S`, `ALLSIDES-L`
- `--use_aug`: add augmented articles of the training fold
- `--save_model`: save the best checkpoint of each fold

Other options are in `panther/config.py`. The settings in the paper are in `scripts/run_semeval.sh`, `scripts/run_allsides.sh` and `scripts/run_ablation.sh`.

### Political KG construction

```
python -m spacy download en_core_web_sm
python -m kg_construction.build_kg --input posts.jsonl --subreddit Liberal --out_dir kg/output/liberal
```

Entities of 6 types (PERSON, ORG, NORP, EVENT, GPE, LOC) are extracted with spaCy, and triplets that appear less than 3 times are removed (`--min_freq`).
The output directory has `entities.dict`, `relations.dict`, `train/valid/test.txt` and `check_sample.tsv` for manual checking.

### KGE

```
python -m kge.train --kg_dir kg/output/liberal --prefix liberal --model CompoundE --dim 512
```

`--model`: `TransE`, `RotatE`, `HAKE`, `CompoundE`. Link prediction results (MR, MRR, Hits@1/3/10) are printed and saved with the embeddings in `{out_dir}/{prefix}.{model}.{dim}/`, which `main.py` reads with `--kg_path` and `--kge`.

Tests:

```
python -m unittest discover -s tests -t .
```

## Citation

Please cite our paper if you have used the code in your work. You can use the following BibTex citation:

```
@inproceedings{ryu2026panther,
  title={PANther: Party-specific Attention-based Networks for Accurate Political Perspective Detection},
  author={Ryu, Seongeun and Kim, Sang-Wook},
  booktitle={Proceedings of the 41st ACM/SIGAPP Symposium on Applied Computing (SAC)},
  pages={1--8},
  year={2026},
  doi={10.1145/3748522.3780001}
}
```

import argparse
import os

from .clean import clean_triplets
from .extract import ENTITY_TYPES, extract_triplets, load_nlp
from .export import export_kg, sample_for_check
from .reddit import load_posts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, nargs="+")
    p.add_argument("--subreddit", default=None)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--spacy_model", default="en_core_web_sm")
    p.add_argument("--min_freq", type=int, default=3)
    p.add_argument("--types", nargs="+", default=list(ENTITY_TYPES))
    p.add_argument("--n_check", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    posts = []
    for path in args.input:
        posts += load_posts(path, subreddit=args.subreddit)
    print("posts: {}".format(len(posts)))

    nlp = load_nlp(args.spacy_model)
    raw = list(extract_triplets(posts, nlp, types=tuple(args.types)))
    triplets = clean_triplets(raw, min_freq=args.min_freq)
    print("triplets: {} raw -> {} kept".format(len(raw), len(triplets)))

    n_ent, n_rel, sizes = export_kg(triplets, args.out_dir, seed=args.seed)
    print("entities {}, relations {}, train/valid/test {}".format(n_ent, n_rel, sizes))
    n = sample_for_check(triplets, os.path.join(args.out_dir, "check_sample.tsv"),
                         n=args.n_check, seed=args.seed)
    print("wrote {} rows for manual check".format(n))


if __name__ == "__main__":
    main()

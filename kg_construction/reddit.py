import csv
import json
import os
import re
from typing import Iterator, List

_URL = re.compile(r"https?://\S+|www\.\S+")
_MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_SPACES = re.compile(r"\s+")
_SKIP = {"[deleted]", "[removed]", ""}


def clean_post(text: str) -> str:
    text = _MD_LINK.sub(r"\1", text)
    text = _URL.sub(" ", text)
    text = text.replace("&amp;", "&").replace("&gt;", ">").replace("&lt;", "<")
    return _SPACES.sub(" ", text).strip()


def _iter_records(path: str) -> Iterator[dict]:
    ext = os.path.splitext(path)[1]
    if ext in (".jsonl", ".ndjson"):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)
    elif ext == ".json":
        with open(path, encoding="utf-8") as f:
            yield from json.load(f)
    elif ext == ".csv":
        with open(path, encoding="utf-8", newline="") as f:
            yield from csv.DictReader(f)
    else:
        raise ValueError("unsupported file: {}".format(path))


def load_posts(path: str, subreddit: str = None, min_words: int = 5) -> List[str]:
    """Posts (title + body) from a Reddit dump (jsonl / json / csv)."""
    posts = []
    for rec in _iter_records(path):
        if subreddit and rec.get("subreddit", "").lower() != subreddit.lower():
            continue
        body = rec.get("selftext") or rec.get("body") or ""
        body = "" if body.strip() in _SKIP else body
        text = clean_post("{} {}".format(rec.get("title", ""), body))
        if len(text.split()) >= min_words:
            posts.append(text)
    return posts

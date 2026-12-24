import re
from collections import Counter
from typing import Dict, Iterable, List

PAD, UNK, SEP = "<pad>", "<unk>", "<sep>"
SPECIALS = [PAD, UNK, SEP]

# same rules as torchtext basic_english (+ url / hashtag removal)
_PATTERNS = [
    (re.compile(r"<sep>"), " <sep> "),
    (re.compile(r"http\S+"), " "),
    (re.compile(r"#"), " "),
    (re.compile(r"\'"), " '  "),
    (re.compile(r"\""), ""),
    (re.compile(r"\."), " . "),
    (re.compile(r"<br \/>"), " "),
    (re.compile(r","), " , "),
    (re.compile(r"\("), " ( "),
    (re.compile(r"\)"), " ) "),
    (re.compile(r"!"), " ! "),
    (re.compile(r"\?"), " ? "),
    (re.compile(r";"), " "),
    (re.compile(r":"), " "),
    (re.compile(r"\s+"), " "),
]


def tokenize(text) -> List[str]:
    text = str(text).lower()
    for pattern, repl in _PATTERNS:
        text = pattern.sub(repl, text)
    return text.split()


def split_sentences(tokens: List[str]) -> List[List[str]]:
    # articles are pre-split with <SEP>; use '.' if there is no marker
    marker = SEP if SEP in tokens else "."
    sentences, current = [], []
    for tok in tokens:
        if tok == marker:
            if current:
                sentences.append(current)
            current = []
        else:
            current.append(tok)
    if current:
        sentences.append(current)
    return sentences

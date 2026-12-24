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


class Vocab:
    # 0: <pad>, 1: <unk>, 2: <sep>

    def __init__(self, itos: List[str]):
        self.itos = list(itos)
        self.stoi: Dict[str, int] = {tok: i for i, tok in enumerate(self.itos)}
        self.pad_index = self.stoi[PAD]
        self.unk_index = self.stoi[UNK]

    @classmethod
    def build(cls, token_iter: Iterable[List[str]], min_freq: int = 1) -> "Vocab":
        counter = Counter()
        for tokens in token_iter:
            counter.update(tokens)
        words = sorted((w for w, c in counter.items() if c >= min_freq and w not in SPECIALS),
                       key=lambda w: (-counter[w], w))
        return cls(SPECIALS + words)

    def __len__(self) -> int:
        return len(self.itos)

    def __getitem__(self, token: str) -> int:
        return self.stoi.get(token, self.unk_index)

    def __contains__(self, token: str) -> bool:
        return token in self.stoi

    def lookup_indices(self, tokens: List[str]) -> List[int]:
        return [self[t] for t in tokens]

from typing import Iterable, Iterator, List, Tuple

ENTITY_TYPES = ("PERSON", "ORG", "NORP", "EVENT", "GPE", "LOC")

Triplet = Tuple[str, str, str]


def load_nlp(model: str = "en_core_web_sm"):
    try:
        import spacy
    except ImportError as e:
        raise ImportError("spacy is required: pip install spacy && "
                          "python -m spacy download {}".format(model)) from e
    return spacy.load(model)


def entity_name(ent) -> str:
    # "the Republican Party's" and "Republican Party" -> Republican_Party
    words = ent.text.replace("\u2019", "'").split()
    if words and words[0].lower() == "the":
        words = words[1:]
    if words and words[-1].endswith("'s"):
        words[-1] = words[-1][:-2]
    return "_".join(w for w in words if w)


def _ancestors(token):
    chain = [token]
    while token.head is not token:
        token = token.head
        chain.append(token)
    return chain


def relation_between(e1, e2):
    """Verb lemma at the lowest common head of two entity spans, or None."""
    up1 = _ancestors(e1.root)
    ids2 = {t.i for t in _ancestors(e2.root)}
    for tok in up1:
        if tok.i in ids2:
            if tok.pos_ in ("VERB", "AUX"):
                return tok.lemma_.lower()
            return None
    return None


def sentence_triplets(sent, types=ENTITY_TYPES) -> List[Triplet]:
    ents = [e for e in sent.ents if e.label_ in types]
    out = []
    for i in range(len(ents)):
        for j in range(i + 1, len(ents)):
            rel = relation_between(ents[i], ents[j])
            if rel:
                out.append((entity_name(ents[i]), rel, entity_name(ents[j])))
    return out


def extract_triplets(texts: Iterable[str], nlp, batch_size: int = 64,
                     types=ENTITY_TYPES) -> Iterator[Triplet]:
    for doc in nlp.pipe(texts, batch_size=batch_size):
        for sent in doc.sents:
            yield from sentence_triplets(sent, types)

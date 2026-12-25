import os
import tempfile
import unittest

from kg_construction.clean import clean_triplets
from kg_construction.export import export_kg, sample_for_check
from kg_construction.extract import entity_name, sentence_triplets


class _Tok:
    def __init__(self, i, text, pos, lemma=None):
        self.i, self.text, self.pos_ = i, text, pos
        self.lemma_ = lemma or text.lower()
        self.head = self


class _Span:
    def __init__(self, toks, label):
        self.label_ = label
        self.text = " ".join(t.text for t in toks)
        self.root = toks[-1]


class _Sent:
    def __init__(self, ents):
        self.ents = ents


def _sentence():
    # Joe Biden criticized the Republican Party yesterday
    w = [_Tok(0, "Joe", "PROPN"), _Tok(1, "Biden", "PROPN"),
         _Tok(2, "criticized", "VERB", "criticize"), _Tok(3, "the", "DET"),
         _Tok(4, "Republican", "PROPN"), _Tok(5, "Party", "PROPN"),
         _Tok(6, "yesterday", "NOUN")]
    w[0].head = w[1]; w[1].head = w[2]; w[3].head = w[5]
    w[4].head = w[5]; w[5].head = w[2]; w[6].head = w[2]
    return _Sent([_Span(w[0:2], "PERSON"), _Span(w[4:6], "ORG"), _Span(w[6:7], "DATE")])


class TestKG(unittest.TestCase):
    def test_sentence_triplets(self):
        self.assertEqual(sentence_triplets(_sentence()),
                         [("Joe_Biden", "criticize", "Republican_Party")])

    def test_entity_name(self):
        class E:
            def __init__(self, text):
                self.text = text
        for text in ("the Republican Party's", "Republican  Party", "The Republican Party\u2019s"):
            self.assertEqual(entity_name(E(text)), "Republican_Party")

    def test_clean(self):
        x = [("A_B", "visit", "C_D")] * 3 + [("A_B", "visit", "E_F")] * 2 \
            + [("A_B", "be", "C_D")] * 3 + [("A_B", "win", "2020")] * 3
        self.assertEqual(clean_triplets(x), [("A_B", "visit", "C_D")])

    def test_export(self):
        trips = [("e{}".format(i), "r{}".format(i % 3), "e{}".format(i + 1)) for i in range(40)]
        with tempfile.TemporaryDirectory() as d:
            n_ent, n_rel, sizes = export_kg(trips, d)
            self.assertEqual((n_ent, n_rel, sum(sizes)), (41, 3, 40))
            with open(os.path.join(d, "entities.dict")) as f:
                self.assertEqual(f.readline().strip(), "0\te0")
            n = sample_for_check(trips, os.path.join(d, "check.tsv"), n=10)
            self.assertEqual(n, 10)


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np

from panther.knowledge import align_to_vocab
from panther.text import Vocab, split_sentences, tokenize


class TextTest(unittest.TestCase):

    def test_tokenize(self):
        self.assertEqual(tokenize("Hello, World. <SEP> Bye!"), ["hello", ",", "world", ".", "<sep>", "bye", "!"])

    def test_split_sentences(self):
        self.assertEqual(split_sentences(["a", "b", "<sep>", "c"]), [["a", "b"], ["c"]])
        self.assertEqual(split_sentences(["a", ".", "b"]), [["a"], ["b"]])

    def test_vocab_specials(self):
        vocab = Vocab.build([["b", "a", "a"]])
        self.assertEqual(vocab.pad_index, 0)
        self.assertEqual(vocab.unk_index, 1)
        self.assertEqual(vocab["a"], 3)
        self.assertEqual(vocab["zzz"], vocab.unk_index)

    def test_align_first_match(self):
        vocab = Vocab.build([["trump", "biden"]])
        entities = ["trump", "unknown", "trump", "biden"]
        emb = np.arange(4, dtype=np.float32)[:, None].repeat(2, axis=1)
        table = align_to_vocab(entities, emb, vocab)
        self.assertEqual(table[vocab["trump"]].tolist(), [0.0, 0.0])
        self.assertEqual(table[vocab["biden"]].tolist(), [3.0, 3.0])
        self.assertEqual(table[vocab.unk_index].abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()

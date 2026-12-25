import unittest

import torch

from panther.config import get_args
from panther.knowledge import KnowledgeTables
from panther.models import PANther
from panther.models.cross_party import CrossPartyGate, CrossPartyKnowledgeEncoder, KnowledgeAttention
from panther.models.encoder import HierarchicalEncoder

V, D = 20, 16


def dummy_knowledge():
    torch.manual_seed(0)
    common, lib, con = torch.zeros(V, D), torch.zeros(V, D), torch.zeros(V, D)
    common[5:10] = torch.randn(5, D)
    lib[3:8] = torch.randn(5, D)
    con[6:12] = torch.randn(6, D)
    return KnowledgeTables(common, lib, con)


class CrossPartyTest(unittest.TestCase):

    def test_gate(self):
        gate = CrossPartyGate(D)
        e_lib, e_con = torch.randn(4, D), torch.randn(4, D)
        e_pol, theta = gate(e_lib, e_con)
        self.assertTrue(((theta > 0) & (theta < 1)).all())
        self.assertTrue(torch.allclose(e_pol, theta * e_con + (1 - theta) * e_lib))

    def test_knowledge_attention(self):
        attn = KnowledgeAttention(D)
        e_pol, e_com = torch.randn(4, D), torch.randn(4, D)
        e_final, alpha = attn(e_pol, e_com)
        self.assertTrue(torch.allclose(alpha.sum(-1), torch.ones(4)))
        expected = e_pol + alpha[:, :1] * e_pol + alpha[:, 1:] * e_com
        self.assertTrue(torch.allclose(e_final, expected, atol=1e-6))

    def test_non_entity_words_unchanged(self):
        enc = CrossPartyKnowledgeEncoder(dummy_knowledge(), D, dropout=0.0)
        tokens = torch.tensor([[1, 2, 6, 15]])
        words = torch.randn(1, 4, D)
        out = enc(words, tokens)
        self.assertTrue(torch.equal(out[0, [0, 1, 3]], words[0, [0, 1, 3]]))
        self.assertFalse(torch.equal(out[0, 2], words[0, 2]))


class EncoderTest(unittest.TestCase):

    def test_padding_is_ignored(self):
        enc = HierarchicalEncoder(D, 4, 32, 1, 0.0, max_words=6, max_sentence=3).eval()
        title, sents = torch.randn(2, 6, D), torch.randn(2, 3, 6, D)
        title_mask = torch.ones(2, 6, dtype=torch.bool)
        sent_mask = torch.zeros(2, 3, 6, dtype=torch.bool)
        sent_mask[:, 0, :4] = True
        out1 = enc(title, title_mask, sents, sent_mask)

        sents2 = sents.clone()
        sents2[~sent_mask] = torch.randn(int((~sent_mask).sum()), D)
        out2 = enc(title, title_mask, sents2, sent_mask)
        self.assertFalse(torch.isnan(out1).any())
        self.assertTrue(torch.allclose(out1, out2, atol=1e-5))


class PANtherTest(unittest.TestCase):

    def test_forward_backward(self):
        args = get_args(["--embed_size", str(D), "--max_words", "6", "--max_sentence", "3", "--d_hid", "32"])
        model = PANther(V, 3, dummy_knowledge(), args)
        titles = torch.randint(1, V, (2, 6))
        sentences = torch.randint(0, V, (2, 3, 6))
        sentences[:, 2] = 0
        logits = model(titles, sentences)
        self.assertEqual(tuple(logits.shape), (2, 3))
        logits.sum().backward()
        self.assertIsNotNone(model.knowledge_encoder.gate.gate.weight.grad)
        self.assertIsNone(model.knowledge_encoder.common.weight.grad)

    def test_ablations(self):
        tokens = torch.tensor([[1, 4, 6, 11, 0, 0]])
        for name in ("PANther-PKG", "PANther-CPA"):
            args = get_args(["--model", name, "--embed_size", str(D), "--max_words", "6",
                             "--max_sentence", "3", "--d_hid", "32"])
            model = PANther(V, 2, dummy_knowledge(), args).eval()
            words = model.embeddings(tokens) * D ** 0.5
            changed = (model.embed(tokens) - words).abs().sum(-1).ne(0)[0].tolist()
            # PKG: common rows 5-9 only, CPA: any KG row
            expected = [False, False, True, False, False, False] if name == "PANther-PKG" \
                else [False, True, True, True, False, False]
            self.assertEqual(changed, expected)
            logits = model(tokens, tokens.unsqueeze(1).repeat(1, 3, 1))
            self.assertEqual(tuple(logits.shape), (1, 2))


if __name__ == "__main__":
    unittest.main()

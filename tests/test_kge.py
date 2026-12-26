import unittest

import torch

from kge.data import TrainDataset
from kge.evaluate import link_prediction, true_sets
from kge.models import MODELS

E, R, D = 12, 3, 8


class KGETest(unittest.TestCase):

    def test_negatives_skip_true_tails(self):
        trips = [(0, 0, t) for t in range(1, 6)] + [(6, 1, 7)]
        ds = TrainDataset(trips, E, num_neg=20, mode="tail")
        _, neg, _ = ds[0]
        self.assertFalse(set(neg.tolist()) & {1, 2, 3, 4, 5})

    def test_score_shapes(self):
        pos = torch.tensor([[0, 1, 2], [3, 2, 4]])
        neg = torch.randint(0, E, (2, 5))
        for name, cls in MODELS.items():
            m = cls(E, R, D)
            self.assertEqual(tuple(m(pos).shape), (2, 1), name)
            self.assertEqual(tuple(m(pos, neg, "head").shape), (2, 5), name)
            self.assertEqual(tuple(m(pos, neg, "tail").shape), (2, 5), name)
            self.assertEqual(m.entity_vectors().shape, (E, D), name)

    def test_filtered_rank(self):
        class Fixed(torch.nn.Module):
            # entity 5 always scores highest, then 4, 3, ...
            def forward(self, pos, cand=None, mode="single"):
                return cand.float() if cand is not None else torch.zeros(len(pos), 1)

        test = [(0, 0, 4)]
        heads, tails = true_sets(test, [(0, 0, 5)])
        m = link_prediction(Fixed(), test, 6, heads, tails)
        # tail: 5 is filtered -> rank 1, head: 0 is lowest -> rank 6
        self.assertAlmostEqual(m["MR"], 3.5)
        self.assertAlmostEqual(m["Hits@1"], 0.5)


if __name__ == "__main__":
    unittest.main()

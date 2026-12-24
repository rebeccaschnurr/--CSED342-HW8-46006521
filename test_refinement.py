"""Run with python -m unittest test_refinement -v."""
import unittest
import torch
from model_refined import GPT, GPTConfig, recurrence
from model import GPT as Original


class Checks(unittest.TestCase):
    def test_counts(self):
        rows = [[0, 1, 2, 0, 1, 2, 0, 1], [2]*8]
        for k, actual in enumerate(recurrence(torch.tensor(rows), 4, 4)):
            expected = torch.zeros_like(actual)
            for b, row in enumerate(rows):
                for t in range(len(row)):
                    for j in range(k, t+1):
                        if row[j-k:j] == row[t-k+1:t+1]:
                            expected[b, t, row[j]] += 1
            torch.testing.assert_close(actual, expected.log1p())

    def test_causality_and_identity(self):
        cfg = GPTConfig(n_layer=1, n_embd=16, n_head=2)
        base, refined = Original(cfg).eval(), GPT(cfg).eval()
        refined.load_state_dict(base.state_dict(), strict=False)
        x = torch.tensor([[4, 5, 4, 5, 4, 4]])
        torch.testing.assert_close(base(x), refined(x))
        with torch.no_grad():
            refined.cache_weights.fill_(0.2)
        torch.testing.assert_close(refined(x)[:, :4], refined(x[:, :4]))
        refined(x).sum().backward()
        self.assertTrue((refined.cache_weights.grad > 0).all())

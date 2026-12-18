"""Run with python -m unittest discover -s tests -p test_full_ar_torch.py"""
import unittest

import torch

from train_lm import ContextAssociativeLM, pcaf_context_full_ar_target_log_probs


class FullARCausalityTest(unittest.TestCase):
    @torch.no_grad()
    def test_semantic_prefix(self):
        # Same first token and target, different suffixes. Zero weights give
        # uniform parametric P=1/8 and gate=1/2 whenever the cache is nonempty.
        blocks = torch.tensor([[1, 2, 3, 4, 5, 6], [1, 2, 2, 2, 2, 6]])
        # No history at t=0. At t=1..3 the second row's legal records
        # all predict 2. At t=4 neither row has seen the target 6.
        expected = torch.tensor([[2, 1, 1, 1, 1], [2, 9, 9, 9, 1]]) / 16
        for mode in ("semantic_hash", "hybrid_semantic_hash"):
            with self.subTest(mode=mode):
                model = ContextAssociativeLM(
                    vocab_size=8, d_model=8, d_hidden=16, local_layers=0,
                    semantic_buckets=4, top_k=4, context_order=1, candidate_mode=mode,
                ).eval()
                for p in model.parameters():
                    p.zero_()
                logp, _ = pcaf_context_full_ar_target_log_probs(
                    model, blocks[:, :-1], blocks[:, 1:], routing_chunk_size=2,
                )
                torch.testing.assert_close(logp.exp(), expected, atol=1e-7, rtol=0)

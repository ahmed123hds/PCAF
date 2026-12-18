"""Run with python -m unittest discover -s tests -p test_full_ar_jax.py"""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from jax_tpu.train_pcaf_jax import init_params, pcaf_forward_full_ar_target_log_probs


class FullARCausalityTest(unittest.TestCase):
    def test_semantic_prefix(self):
        # Same first token and target, different suffixes. Zero weights give
        # uniform parametric P=1/8 and gate=1/2 whenever the cache is nonempty.
        blocks = jnp.array([[1, 2, 3, 4, 5, 6], [1, 2, 2, 2, 2, 6]])
        # No history at t=0. At t=1..3 the second row's legal records
        # all predict 2. At t=4 neither row has seen the target 6.
        expected = np.array([[2, 1, 1, 1, 1], [2, 9, 9, 9, 1]]) / 16
        params = init_params(
            jax.random.PRNGKey(0), vocab_size=8, d_model=8, d_hidden=16,
            local_layers=0, local_kernel_size=3, semantic_buckets=4,
        )
        params = jax.tree_util.tree_map(jnp.zeros_like, params)
        for mode in ("semantic_hash", "hybrid_semantic_hash"):
            with self.subTest(mode=mode):
                logp, _ = pcaf_forward_full_ar_target_log_probs(
                    params, blocks[:, :-1], blocks[:, 1:], vocab_size=8, d_model=8,
                    num_buckets=32768, top_k=4, context_order=1, routing_mode=mode,
                    semantic_buckets=4, semantic_temperature=0.2, semantic_score_scale=1.,
                    use_cache=True, use_gate=True, fixed_cache_weight=0.5,
                )
                np.testing.assert_allclose(jnp.exp(logp), expected, atol=1e-7, rtol=0)

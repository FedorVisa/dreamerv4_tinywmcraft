"""Numerical contracts and a production-model rollout/update smoke check."""
import unittest
from pathlib import Path
from dreamerv4.policy import train_imagination as m

np, jnp, jax, nnx = m.np, m.jnp, m.jax, m.nnx


class ImaginationTests(unittest.TestCase):
    def test_lambda_indexing_and_terminal_reward(self):
        rewards = jnp.array([[1., -2., 3.]])
        values = jnp.array([[10., 20., 30., 40.]])
        c = jnp.ones_like(rewards)
        np.testing.assert_allclose(m.lambda_returns(rewards, c, values, .9, 0), [[19., 25., 39.]])
        np.testing.assert_allclose(m.lambda_returns(rewards, c, values, .9, 1), [[30.79, 33.1, 39.]], atol=1e-5)
        c = c.at[:, 1].set(0)
        target = m.lambda_returns(rewards, c, values, .9, .95)
        self.assertAlmostEqual(float(target[0, 1]), -2.)
        self.assertAlmostEqual(float(target[0, -1]), 39., places=4)
        np.testing.assert_array_equal(jax.grad(lambda r: m.lambda_returns(r, c, values).sum())(rewards), 0.)

    def test_pmpo_group_weights_and_empty_groups(self):
        head = m.bc.PolicyHead(5)
        h = jax.random.normal(jax.random.key(7), (1, 4, 256))
        actions = jnp.array([[0, 1, 2, 3]])
        advantages = jnp.array([[1., -1., -2., -3.]])
        valid = jnp.ones((1, 4), bool)
        prior = jax.nn.log_softmax(m.policy_logits(head, h))
        loss, metrics = m.actor_loss(head, h, actions, advantages, prior, valid)
        selected = np.asarray(jnp.take_along_axis(prior, actions[..., None], -1)[..., 0])[0]
        self.assertAlmostEqual(float(loss), .5*selected[1:].mean()-.5*selected[0], places=5)
        self.assertEqual(float(metrics['kl']), 0.)
        for a, mask in ((jnp.ones_like(advantages), valid), (-jnp.ones_like(advantages), valid),
                        (advantages, jnp.zeros_like(valid))):
            (v, _), grads = nnx.value_and_grad(m.actor_loss, has_aux=True)(head, h, actions, a, prior, mask)
            self.assertTrue(np.isfinite(v))
            self.assertTrue(all(np.isfinite(np.asarray(g)).all() for g in jax.tree.leaves(grads)))
        self.assertEqual(float(m.actor_loss(head, h, actions, advantages, prior, jnp.zeros_like(valid))[0]), 0.)

    def test_masks_and_detached_inputs(self):
        actor, prior, value = m.bc.PolicyHead(8), m.bc.PolicyHead(9), m.ValueHead(2)
        h = jax.random.normal(jax.random.key(3), (2, 3, 256))
        actions = jnp.array([[1, 2, 3], [4, 5, 6]])
        advantages = jnp.array([[1., -1., 1.], [-1., 1., -1.]])
        valid = jnp.array([[True, True, False], [True, False, False]])
        pl = jax.nn.log_softmax(m.policy_logits(prior, h))
        a = m.actor_loss(actor, h, actions, advantages, pl, valid)
        altered_h = jnp.where(valid[..., None], h, 100.)
        b = m.actor_loss(actor, altered_h, jnp.where(valid, actions, 16),
            jnp.where(valid, advantages, -1e5), jax.nn.log_softmax(m.policy_logits(prior, altered_h)), valid)
        np.testing.assert_allclose(a[0], b[0])
        np.testing.assert_allclose(a[1]['kl'], b[1]['kl'])
        np.testing.assert_allclose(a[1]['entropy'], b[1]['entropy'])
        np.testing.assert_allclose(m.value_loss(value, h, advantages, valid),
            m.value_loss(value, altered_h, jnp.where(valid, advantages, 999.), valid))
        for arg in (1, 3, 4):
            grad = jax.grad(lambda hh, aa, pp: m.actor_loss(actor, hh, actions, aa, pp, valid)[0],
                argnums={1: 0, 3: 1, 4: 2}[arg])(h, advantages, pl)
            np.testing.assert_array_equal(grad, 0.)
        grad = nnx.grad(lambda head: m.actor_loss(head, h, actions, advantages, pl, valid)[0])(actor)
        self.assertGreater(float(m.optax.global_norm(grad)), 0.)
        np.testing.assert_allclose(m.reward.decode(value(h)), 0., atol=1e-5)

    def test_context_boundaries_and_uniform_marginals(self):
        boundary = np.zeros((70, 2), bool)
        boundary[4, 0] = boundary[35, 1] = True
        index = m.context_index(boundary)
        self.assertEqual(len(index), boundary.size)
        endpoints = set()
        for start, stream, length, reset in index:
            endpoint = start + length - 1
            endpoints.add((endpoint, stream))
            self.assertFalse(boundary[start:endpoint, stream].any())
            episode_start = max([0] + (np.flatnonzero(boundary[:endpoint, stream])+1).tolist())
            self.assertEqual(start, max(episode_start, endpoint-31))
            self.assertEqual(reset, start == episode_start)
        self.assertEqual(len(endpoints), boundary.size)
        groups = {length: np.flatnonzero(index[:, 2] == length) for length in range(1, 33)}
        # Exact probability algebra, independent of any finite random histogram.
        for ids in groups.values():
            if len(ids):
                self.assertAlmostEqual((len(ids)/len(index))*(1/len(ids)), 1/len(index))
        raw = jnp.arange(71*2*512, dtype=jnp.float32).reshape(71, 2, 4, 4, 32)
        actions = jnp.arange(140, dtype=jnp.int32).reshape(70, 2) % 17
        rows = jnp.asarray(index[[5, 6]])  # stream0, episode starts at5
        z, incoming, n, real = m.gather_context(raw, actions, jnp.zeros(32), jnp.ones(32), rows[:1])
        self.assertEqual(int(n), 1)
        self.assertEqual(int(incoming[0, 0]), 0)
        np.testing.assert_array_equal(z[0, 0], raw[5, 0])

    def test_production_rollout_and_update(self):
        model = m.train.load_model(Path('runs/original-ft-full-seed0/model.npz'))
        actor, _ = m.bc.load_policy(Path('runs/bc-frozen-original-ft-full-seed0-10000/policy.npz'))
        prior = nnx.clone(actor)
        value = m.ValueHead(17)
        frozen, prior_hash = m.bc.state_hash(model), m.bc.state_hash(prior)
        z = jax.random.normal(jax.random.key(15), (2, 32, 4, 4, 32))
        state = (z, jnp.zeros((2, 32), jnp.int32), jnp.int32(32), jnp.int32(32))
        # Force terminal on the first transition to exercise terminal post-state reward.
        model.wm.done.layers[-1].kernel[...] = jnp.zeros_like(model.wm.done.layers[-1].kernel[...])
        model.wm.done.layers[-1].bias[...] = jnp.full_like(model.wm.done.layers[-1].bias[...], 100.)
        # Fixed nonzero negative reward makes terminal inclusion exact, independent
        # of shape-dependent BF16 GEMM rounding in a separate readout invocation.
        model.wm.reward.layers[-1].kernel[...] = jnp.zeros_like(model.wm.reward.layers[-1].kernel[...])
        model.wm.reward.layers[-1].bias[...] = jnp.full_like(model.wm.reward.layers[-1].bias[...], -20.).at[124].set(20.)
        forced_hash = m.bc.state_hash(model)
        rollout = m.imagine(model, actor, state, jax.random.key(4), horizon=3)
        h, actions, rewards, c, valid, hazards = map(np.asarray, rollout)
        self.assertEqual(h.shape, (2, 4, 256))
        np.testing.assert_array_equal(valid, [[1, 0, 0], [1, 0, 0]])
        np.testing.assert_array_equal(c, 0)
        np.testing.assert_array_equal(actions[:, 1:], 0)
        np.testing.assert_array_equal(rewards[:, 1:], 0)
        self.assertTrue((rewards[:, 0] < -.1).all())
        np.testing.assert_allclose(rewards[:, 0], m.reward.decode(model.wm.reward(jnp.asarray(h[:, 1]))), atol=1e-6)
        before = m.bc.state_hash(actor), m.bc.state_hash(value)
        metrics, targets, advantages, audit = m.update_heads(actor, value, prior, m.optimizer(actor, 3e-5),
            m.optimizer(value, 3e-4), rollout, jnp.float32(.997), jnp.float32(.95))
        np.testing.assert_allclose(np.asarray(targets)[:, 0], rewards[:, 0])
        self.assertEqual(float(metrics['active_transitions']), 2)
        self.assertEqual(float(metrics['done_fraction']), 1)
        self.assertEqual(float(metrics['kl']), 0)
        self.assertTrue(all(np.isfinite(float(v)) for v in metrics.values()))
        self.assertNotEqual(before[0], m.bc.state_hash(actor))
        self.assertNotEqual(before[1], m.bc.state_hash(value))
        self.assertEqual(m.bc.state_hash(model), forced_hash)
        self.assertEqual(m.bc.state_hash(prior), prior_hash)
        self.assertNotEqual(forced_hash, frozen)  # Only test fixture changed the local model.


if __name__ == '__main__':
    unittest.main(verbosity=2)

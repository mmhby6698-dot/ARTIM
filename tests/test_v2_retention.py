"""v2.0.0-alpha.2: retention (consolidation), symbol cost, stricter curriculum."""

import random
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

if np is not None:
    from cognition.v2.brain import N_ACT, V2Brain
    from core.v2_runner import V2Runner


def bandit_prob(b, cue_inputs, rng, episodes, learn=True, target=None):
    """Contextual bandit on the move head; returns mean prob of the rewarded move."""
    eye = np.eye(4)
    probs = []
    for _ in range(episodes):
        cue = rng.randrange(len(cue_inputs))
        x = eye[cue_inputs[cue]]
        want = cue if target is None else target
        if learn:
            move = b.act(x)[0]
            b.observe(1.0 if move == want else 0.0, True)
        else:
            h = b._core(x, np.zeros(b.H), np.zeros(N_ACT))
            logits = b.p["W_move"].dot(h) + b.p["b_move"]
            e = np.exp(logits - logits.max())
            probs.append(float(e[want] / e.sum()))
    return sum(probs) / len(probs) if probs else None


@unittest.skipIf(np is None, "numpy not installed")
class RetentionTests(unittest.TestCase):
    def retained(self, consolidate, seed):
        g = {"hidden": 12, "lr": 0.01, "curiosity": 0.0, "replay_k": 0, "lr_decay_updates": 0,
             "consolidation_rate": 0.0002 if consolidate else 0.0, "consolidation_pull": 0.02 if consolidate else 0.0}
        b = V2Brain(4, g, seed=seed)
        rng = random.Random(seed + 1)
        bandit_prob(b, [0, 1], rng, 2500)                 # learn: cue -> matching move
        learned = bandit_prob(b, [0, 1], rng, 300, learn=False)
        eye = np.eye(4)
        for _ in range(400):                              # interfering experience: reversed feedback
            cue = rng.randrange(2)
            move = b.act(eye[cue])[0]
            b.observe(1.0 if move == 1 - cue else 0.0, True)
        after = bandit_prob(b, [0, 1], rng, 300, learn=False)
        return learned, after

    def test_consolidation_retains_behaviour_better(self):
        with_c = [self.retained(True, s) for s in (3, 5)]
        without = [self.retained(False, s) for s in (3, 5)]
        for learned, _after in with_c + without:
            self.assertGreater(learned, 0.85)
        mean_with = sum(a for _l, a in with_c) / 2.0
        mean_without = sum(a for _l, a in without) / 2.0
        self.assertGreater(mean_with, mean_without + 0.1)

    def test_symbol_emission_drops_with_cost(self):
        def rate(cost, seed=5):
            r = V2Runner({"v2_n_orgs": 1, "v2_size": 12, "v2_food_density": 0.06, "v2_emit_cost": cost, "v2_auto_advance": False}, seed=seed)
            for _ in range(35000):
                r.step()
            before = sum(v for k, v in r.world.counters.items() if k.startswith("emit_"))
            for _ in range(5000):
                r.step()
            return (sum(v for k, v in r.world.counters.items() if k.startswith("emit_")) - before) / 5000.0
        costly, free = rate(0.5), rate(0.0)
        self.assertLess(costly, 0.5 * free)
        self.assertLess(costly, 0.25)  # initial emission probability is about 0.29

    def test_symbol_none_is_the_default_at_birth(self):
        b = V2Brain(10, seed=1)
        p = np.exp(b.p["b_emit"])
        self.assertGreater(p[0] / p.sum(), 0.6)

    def test_curriculum_ignores_a_short_lucky_streak_and_regresses_on_collapse(self):
        r = V2Runner({"v2_n_orgs": 1, "v2_size": 12}, seed=6)

        def fake(n, span):
            for _ in range(n):
                r.lives.append({"life": r.life, "lifespan": span, "level": r.world.level})
                r.life += 1
        r.tick = 10 ** 6
        fake(3, 50000)                     # 3 lucky long lives
        r._curriculum()
        self.assertEqual(r.world.level, 0)
        fake(7, 2500)                      # now 10 in a row above the threshold
        r._curriculum()
        self.assertEqual(r.world.level, 1)
        fake(10, 3000)                     # stable again, but too soon after the advance
        r._curriculum()
        self.assertEqual(r.world.level, 1)
        fake(8, 100)                       # collapse at the new level -> step back
        r._curriculum()
        self.assertEqual(r.world.level, 0)
        self.assertEqual(r.level_history[-1]["reason"], "collapse")

    def test_human_symbol_trace_lasts_and_decays(self):
        from world.v2_world import V2World
        w = V2World({"v2_size": 12}, seed=7)
        at = 4 * 7 + 11
        w.send_symbol(3)
        vals = []
        for _ in range(70):
            vals.append(w.observe(7)[at + 3])
            w.step((0, 0, 0))
        self.assertEqual(vals[0], 1.0)
        self.assertGreater(vals[40], 0.0)
        self.assertLess(vals[40], vals[10])
        self.assertEqual(vals[65], 0.0)


if __name__ == "__main__":
    unittest.main()

from fractions import Fraction as Q
import unittest
from experiments.E5_01_review.tree import example
from wms.study.review import State, Query, Reply, Scenario, plan
from wms.study.dispatch import Measurement, Proposal, gate, review, update_existing


class ReviewPolicy(unittest.TestCase):

    def test_exact_tree(self):
        common = dict(budget=2, deadline=2)
        a, b, c = (plan(*example(), mode=m, **common) for m in ["greedy", "fixed", "adaptive"])
        self.assertEqual((a.rejected, b.passed, c.passed), (Q(1, 5), Q(2, 5), Q(4, 5)))
        self.assertEqual((a.query.key, b.query.key, c.query.key), ("D", "A", "A"))
        self.assertEqual(c.rejected, 0)
        self.assertEqual(c.cost, 2)
        self.assertEqual(a.cost, 1)
        self.assertEqual(c.follow(Reply("left", 1)).query.key, "B")
        self.assertEqual(c.follow(Reply("right", 1)).query.key, "C")
        with self.assertRaises(ValueError):
            c.follow(Reply("unseen"))

    def test_deadline_duplicate_and_zero_budget(self):
        law = (Scenario(3, (Reply("x", 1), Reply("x", 1), Reply("y", 2))),)
        menu = (Query("A"), Query("duplicate"), Query("late", delay=3))
        for b, t in [(0, 4), (2, 3), (1, 4)]:
            p = plan(State(3), menu, law, mode="adaptive", budget=b, deadline=t)
            self.assertEqual((p.unknown, p.cost), (1, 0))
        q = plan(State(3), menu, law, mode="adaptive", budget=2, deadline=4)
        self.assertEqual((q.passed, q.cost), (1, 2))
        self.assertEqual(State(3, 1, 1).status(), "UNKNOWN")

    def test_conditional_mass_not_marginal_product(self):
        x = (Reply("p", 1), Reply("q", 2))
        y = (Reply("0"), Reply("0"))
        menu = (Query("A"), Query("B"))
        good = plan(State(3), menu, (Scenario(1, x), Scenario(1, y)),
                    budget=2, deadline=2, mode="adaptive")
        bad = plan(State(3), menu, (Scenario(1, (x[0], y[1])), Scenario(1, (y[0], x[1]))),
                   budget=2, deadline=2, mode="adaptive")
        self.assertEqual((good.passed, good.cost, bad.passed), (Q(1, 2), Q(3, 2), 0))
        self.assertEqual(good.follow(x[0]).passed, 1)
        with self.assertRaises(ValueError):
            plan(State(1), menu, (Scenario(1, x),), budget=2, deadline=2, mode="adaptive")

    def test_no_certificate_without_physical_evidence(self):
        self.assertFalse(gate(Proposal(4, .49, .01), risk=True, support=True))
        self.assertTrue(gate(Proposal(4, .0, .5), risk=False, support=True))
        self.assertTrue(gate(Proposal(4, .5, .0), risk=True, support=False))
        for missing in (True, False):
            self.assertEqual(update_existing("UNKNOWN", (Measurement(4, 0, missing),)), "UNKNOWN")
            self.assertEqual(update_existing("PASS", (Measurement(4, 0, missing),)), "PASS")
        with self.assertRaises(ValueError):
            Proposal(0, 0., float("nan"))

    def test_paid_feedback_order(self):
        paid = []
        def buy(site):
            paid.append(site)
            return Measurement(site, int(site == 2), site == 1)
        def choose(obs):
            self.assertEqual(paid, [1])
            self.assertTrue(obs.refuted)
            return 2
        result, log = review("PASS", 1, buy, budget=2, after_miss=choose)
        self.assertEqual((result, len(log)), ("REJECT", 2))
        self.assertEqual(paid, [1, 2])
        paid.clear()
        review("PASS", 1, buy, budget=1, after_miss=self.fail)
        review("REJECT", 1, buy, budget=2, after_miss=self.fail)
        review("PASS", 2, buy, budget=2, after_miss=self.fail)
        self.assertEqual(paid, [1, 2])
        with self.assertRaises(ValueError):
            review("PASS", 1, buy, budget=2, after_miss=lambda r: 1)
        with self.assertRaises(ValueError):
            review("PASS", 1, lambda r: Measurement(4, 1, False), budget=1)

    def test_prefix_reply_binding(self):
        from experiments.E5_01_review.archive import unlock
        paid = Measurement(59, 0, True, 4)
        self.assertEqual(unlock((59, 1, 4, 86), paid), 86)
        with self.assertRaises(ValueError):
            unlock((59, 1, 6, 86), paid)

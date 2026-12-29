import json
import unittest

import numpy as np

from experiments.E4_67C26_update import credit as c


class CreditTest(unittest.TestCase):
    def test_shortfall_before_cheap_request(self):
        price = np.array([16, 8, 16, -1, 17, 0])
        book = c.ledger(price, 'credit')
        np.testing.assert_array_equal(book[:, 3], [12, 8, 16, 12, 12, 1])
        np.testing.assert_array_equal(book[:, 4], [0, 4, 0, 0, 0, 11])
        np.testing.assert_array_equal(book[:, 5], [1, 0, 0, 0, 0, 0])
        stats = c.account(book, 'credit')
        self.assertEqual(stats['second_columns'] + stats['unused'], 72)

    def test_same_clock_and_independent_caps(self):
        for arm, expected in [('plan12', [12]*5), ('plan16', [16]*5),
                              ('prefix12', [8, 12, 12, 12, 12]),
                              ('prefix16', [8, 13, 16, 16, 16])]:
            book = c.ledger(np.array([8, 13, 16, 22, -1]), arm)
            np.testing.assert_array_equal(book[:, 3], expected)
            self.assertFalse(book[:, 1].any())
            self.assertEqual(c.account(book, arm)['second_columns'], sum(expected))

    def test_no_cross_branch_credit(self):
        index = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 1, 1]])
        books, plans = c.allocate(index, np.array([7, 16, 8, 16]))
        np.testing.assert_array_equal(books['credit_book'][:, 3], [7, 12, 8, 16])
        np.testing.assert_array_equal(books['reverse_book'][:, 3], [7, 12, 8, 12])
        self.assertTrue(((plans['credit'] >= 0).sum(1) > 0).all())

    def test_order_and_causality(self):
        price = np.array([16, 16, 8, 8, 12, 0, -1])
        for tag in c.SHARED:
            order = c.order_for(len(price), tag)
            np.testing.assert_array_equal(order, c.order_for(len(price), tag))
            book = c.ledger(price, tag)
            altered = price.copy()
            altered[order[3:]] = 1
            np.testing.assert_array_equal(book[order[:3]], c.ledger(altered, tag)[order[:3]])
            self.assertTrue((np.cumsum(book[order, 3]) <= 12*np.arange(1, 8)).all())

    def test_danger_is_reported(self):
        p = c.p
        rows = np.argwhere(np.ones(c.seg.SHAPE, bool))[:189]
        data = dict(rows=rows, first=np.full((3, 189), 'UNKNOWN'),
                    index=np.column_stack([np.arange(3), np.zeros((3, 2), int)]))
        start = dict(initial=np.full(c.seg.SHAPE, 'UNKNOWN'))
        truth = dict(gap=-np.ones(c.seg.RESULT), last=np.ones(c.seg.RESULT),
                     stopped=np.ones(c.seg.RESULT+(6,)))
        original = {s+'_near_renew__state': start['initial'] for s in p.SCENES}
        books, plans = c.allocate(data['index'], np.array([8, 12, 16]))
        answers = {k: np.full(3, 'UNKNOWN') for k in plans}
        answers.update({k+'_proof': np.ones((3, 3)) for k in plans})
        answers['credit'][0] = 'PASS'
        result, traces, issues = c.score(start, data, books, plans, answers, truth, original)
        self.assertEqual(issues[0]['counts']['unsafe'], 1)
        self.assertEqual(issues[0]['counts']['execution_penetrations'], 1)
        self.assertEqual(result[p.SCENES[0]]['policies']['credit']['pass_gained'], 1)
        self.assertTrue(traces[p.SCENES[0]+'_credit_changed'][0])
        json.dumps(result, allow_nan=False)


if __name__ == '__main__':
    unittest.main()

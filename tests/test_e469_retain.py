import unittest

import numpy as np

from experiments.E4_69_system.retain import allocate, aligned, compact, dependency


class RetentionTests(unittest.TestCase):
    def test_addresses_and_equal_budgets(self):
        packets = [dict(t=t, cols=list(range(n)), z=[1.] * n)
                   for t,n in ((.5,8),(.725,24),(.740,24))]
        modes = allocate(*packets[:2], dict(H=19, E=21, opposite_H=35))
        last, = compact(packets[-1:], [list(range(24))])
        for name, indices in modes.items():
            kept = compact(packets[:2], indices)
            size = sum(len(x[1]) for x in kept)
            self.assertEqual(size, dict(full=32, second=24, none=0).get(name,8))
            if size == 8:
                matched = aligned(last, kept)
                for _, cols, _ in kept:
                    np.testing.assert_array_equal(cols, matched[1])
        self.assertEqual(modes['first8'][0], modes['near8'][1])

    def test_cannot_create_a_return(self):
        last = (.74, np.array([4,2]), np.array([.7,.9]))
        memory = [(.5,np.array([2,4]),np.array([.8,.6]))]
        np.testing.assert_array_equal(aligned(last,memory)[2],[.9,.7])
        with self.assertRaises(ValueError):
            aligned(last, [(.5,np.array([3]),np.array([1.]))])
        with self.assertRaises(ValueError):
            aligned(last, [*memory,(.725,np.array([4,2]),np.array([.9,.6]))])

    def test_deletion_does_not_equal_refutation(self):
        states = {k:dict(state='PASS') for k in ('full','second','first8','none')}
        self.assertEqual(dependency(states),'neither_needed')
        states['none']['state'] = 'UNKNOWN'
        self.assertEqual(dependency(states),'substitutes')
        states['second']['state'] = 'UNKNOWN'
        self.assertEqual(dependency(states),'first_needed')
        states['first8']['state'] = 'UNKNOWN'
        self.assertEqual(dependency(states),'both_needed')
        states['full']['state'] = 'UNKNOWN'
        self.assertEqual(dependency(states),'unresolved')

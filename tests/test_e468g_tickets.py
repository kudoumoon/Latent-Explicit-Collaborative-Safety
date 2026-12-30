import unittest

import numpy as np

from experiments.E4_68G_relations.tickets import unpack


class TicketTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(method='geometry', h=0, d=d, rank=j+1, patch=j, trigger=j % 2,
                          use=int((d == 1 and j == 2) or (d == 0 and j == 0)),
                          expected=.5 if j == 2 or d == 0 else 0., gap=0, center48=0,
                          hit=0, refute=1, response=2)
                     for j, d in np.ndindex(4, 2)]

    def test_tie_break_and_precommitted_choice(self):
        book = unpack(self.rows, 'geometry', (1, 2))
        np.testing.assert_array_equal(book['use'].argmax(1), [[0, 2]])
        self.rows[0]['use'], self.rows[2]['use'] = 0, 1
        with self.assertRaisesRegex(ValueError, 'precommitment'):
            unpack(self.rows, 'geometry', (1, 2))

    def test_address_is_shared_and_not_purchased_twice(self):
        self.rows[3]['patch'] = 0
        with self.assertRaisesRegex(ValueError, 'shared ticket'):
            unpack(self.rows, 'geometry', (1, 2))
        self.rows[2]['patch'] = 0
        with self.assertRaisesRegex(ValueError, 'duplicate purchase'):
            unpack(self.rows, 'geometry', (1, 2))

    def test_reject_partial_and_mistagged_rows(self):
        with self.assertRaisesRegex(ValueError, 'ticket order'):
            unpack(self.rows[:-1], 'geometry', (1, 2))
        self.rows[1]['response'] = 0
        with self.assertRaisesRegex(ValueError, 'physical response'):
            unpack(self.rows, 'geometry', (1, 2))

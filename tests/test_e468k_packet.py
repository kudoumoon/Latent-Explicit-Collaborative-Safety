from itertools import product
import unittest

from experiments.E4_68K_relations.packet import supplemental


class PacketTests(unittest.TestCase):
    def test_only_supplement_unprotected_disagreements(self):
        for base, partner, floor, learned in product((.4, .5, .9), (.4, .5), (True, False), (.3, .5)):
            row = supplemental(base, partner, floor, learned)
            self.assertEqual(row['original'], floor or base >= .5)
            self.assertEqual(row['warning'], floor or base >= .5 or (partner >= .5 and learned >= .5))
            self.assertEqual(row['supplemental'], row['warning'] and not row['original'])
            self.assertEqual(row['conditional'] is None, floor or base >= .5 or partner < .5)

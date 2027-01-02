import unittest
from experiments.E4_69_system import permit as p


class Permits(unittest.TestCase):
    def test_windows(self):
        self.assertEqual(p.slot(3, .75, 10), (.74, 10, 24))
        self.assertEqual(p.slot(3, .75, 25), (.725, 25, 24))
        self.assertEqual(p.slot(1, .75, 0), (.625, 125, 64))
        self.assertEqual(p.slot(0, .625, 0), (.47, 25, 4))

    def test_invalid(self):
        key = (1, 2, 1, 4)
        reply = dict(state='UNKNOWN', contact=False, more=True)
        for token, target in [((1, 2, 1, 0), .735), (key, .75), (key, .70)]:
            with self.assertRaises(ValueError):
                p.validate(key, (token, reply, target, [0]), .625, 1)
        self.assertEqual(p.validate(key, (key, reply, .735, [0]), .625, 1)[1], .735)

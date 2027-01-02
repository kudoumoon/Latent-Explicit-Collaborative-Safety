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
        for token, target in [((1, 2, 1, 0), .735), (key, .75), (key, .65)]:
            with self.assertRaises(ValueError):
                p.validate(key, (token, reply, target, [0]), .625, 1)
        self.assertEqual(p.validate(key, (key, reply, .735, [0]), .625, 1)[1], .735)

    def test_shorter_extension_when_longer_not_proved(self):
        from unittest.mock import patch
        import numpy as np

        masks = {(.625, t): (None, None) for t in (.735, .70)}
        state = (.625, .6, np.array([1., 0.]), None, None, masks)
        results = [dict(state='UNKNOWN', contact=False, more=x) for x in (False, True)]
        with patch.object(p.c, 'infer'), patch.object(p.arc, 'revisit'), \
                patch.object(p.arc, 'update', return_value=('UNKNOWN', False)), \
                patch.object(p.renew, 'certify', side_effect=results) as calls:
            ans, next_q = p.verify(None, state, [], np.arange(8), np.ones(8), 1, .5, .625)
        self.assertEqual([call.args[4] for call in calls.call_args_list], [.735, .70])
        self.assertTrue(ans['more'])
        self.assertEqual(next_q, .70)
        self.assertEqual(p.slot(2, next_q, 25)[1:], (25, 24))
        self.assertEqual(p.targets(2, next_q), (.75,))

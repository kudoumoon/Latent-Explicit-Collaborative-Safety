import tempfile
from pathlib import Path
import unittest

import numpy as np

from experiments.E4_67C11_value.intake import digest
from experiments.E4_67C21_review import static as c


class StaticReview(unittest.TestCase):
    def test_quota_and_different_clocks(self):
        old = np.full(c.SHAPE, 'PASS')
        low = np.zeros((108, 2, 9, 3), int)
        risk = np.zeros(c.SHAPE)
        risk[:, :, :] = np.arange(108)[:, None, None]/108
        pred = dict(H_risk=risk, H_tile=np.zeros_like(low, float),
                    H_request=risk >= .5, H_alert=risk >= .5)
        forecast = {k: np.zeros(c.SHAPE+(2,)) for k in c.MODES}
        _, weights, gate = c.select(old, old, low, pred, forecast)
        self.assertTrue((weights['uniform'] == .5).all())
        self.assertTrue((weights['risk'].reshape(3, 36)[:, :18] == 0).all())
        self.assertTrue((gate[:54] == 0).all())
        self.assertTrue((gate[54:] == 1).all())
        self.assertEqual(c.SAMPLES['half']*36, c.SAMPLES['full']*18)

    def test_phase_whitelist(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/'a.npz'
            np.savez(file, sparse_base=np.array([4]), mirror_base=np.array([object()]))
            selected = c.fields(file, digest(file), ('sparse_base',))
            self.assertEqual(set(selected), {'sparse_base'})
            self.assertEqual(selected['sparse_base'].item(), 4)
            with self.assertRaises(ValueError):
                c.fields(file, '0'*64, ('sparse_base',))

    def test_frozen_phase_plan_does_not_load_unrelated_members(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            tile = np.zeros((108, 2, 9, 3))
            base = np.full(c.SHAPE, 'PASS')
            risk = np.zeros(c.SHAPE)
            z = c.feedback.nominate(risk, tile, tile, base)
            args = dict(H_risk=risk, H_tile=tile, **{'H_'+k: v for k, v in z.items()})
            np.savez(folder/'sparse_pred.npz', **args)
            np.savez(folder/'sparse_forecast.npz', **{
                k: np.zeros(c.SHAPE+(2,)) for k in c.MODES})
            pose = [[1, 0, 0, 0], [0, 0, 1, -.3], [0, -1, 0, 1], [0, 0, 0, 1]]
            np.savez(folder/'observed.npz', sparse_base=base, sparse_low=tile,
                     ids=np.zeros(tile.shape[:-1], int), old=tile, pose=np.tile(pose, (108, 1, 1)),
                     certificate=base, axes=np.zeros((108, 2, 2)), full_low=np.array([object()]))
            meta = {f.stem: digest(f) for f in folder.glob('*.npz')}
            plan = c.prepare(folder, meta, 'sparse')
            self.assertEqual(plan['prob_uniform'].sum(), 54)
            self.assertFalse(plan['request'].any())

    def test_no_stale_rejection(self):
        d = {k: dict(response=np.full(c.SHAPE, 'NONPENETRATION'))
             for k in ('full', 'half', 'quarter')}
        d['reread'] = dict(response=np.full(c.SHAPE, 'PENETRATION'))
        d['full_tile'] = np.full(c.SHAPE, 'UNKNOWN')
        plan = dict(base=np.full(c.SHAPE, 'REJECT'))
        r = c.decisions(plan, d, 'full')
        self.assertTrue((r['proof_reread'] == 'UNKNOWN').all())
        self.assertTrue((r['retain_reread'] == 'REJECT').all())
        self.assertTrue((r['retain_half'] == 'PASS').all())

    def test_contact_and_partial_coverage(self):
        y = np.array([[['CONTACT', 'PENETRATION', 'FREE']]]*3)
        base = np.array([[['REJECT', 'PASS', 'REJECT']]]*3)
        read = np.array([[['UNKNOWN', 'REJECT', 'PASS']]]*3)
        r = c.metrics(y, base, np.full_like(base, 'UNKNOWN', dtype='U7'), read, np.full(3, .5))
        self.assertEqual((r['unknown'], r['fixes'], r['recovered']), (6., 1.5, 1.5))
        self.assertEqual(r['table']['CONTACT_UNKNOWN'], 3.)
        self.assertEqual(r['recovered_contact'], 0.)
        bad = c.metrics(y, read, read, base, np.ones(3))
        self.assertEqual((bad['new_unsafe'], bad['new_normal_reject']), (3., 6.))

    def test_strided_rays_keep_native_coordinates(self):
        row = np.ones(832)
        axes = np.array([[0., 1.], [.6, .8]])
        for name, step in [('half', 2), ('quarter', 4)]:
            expected = c.line(row, axes, name)
            other = row.copy()
            other[np.arange(832) % step != 0] = .4
            self.assertEqual(c.line(other, axes, name), expected)

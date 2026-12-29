from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.E4_68F_relations import targets


class F3Targets(unittest.TestCase):
    def test_corrected_gap_contact_boundaries_and_unresolved(self):
        def row(lo, hi, status):
            return dict(gap_m=[lo, hi], archive_gap_m=[-1., -1.], labels={'lecs': status})

        t = targets.physical([row(-.002, -.0011, 'BLOCK'), row(-.001, .001, 'CONTACT'),
                              row(.75, 1.1, 'FREE')])
        self.assertEqual(t['y'].tolist(), [True, False, False])
        self.assertEqual(t['contact'].tolist(), [False, True, False])
        self.assertEqual(t['gap_upper'][2], 1.1)
        for lo, hi in [(-.002, -.001), (.001, .002), (.01, .02), (0., -.001),
                       (0., float('nan'))]:
            with self.assertRaises(ValueError):
                targets.physical([row(lo, hi, 'CONTACT')])

    def test_dispatch_uses_request_not_candidate_string_or_native_order(self):
        rows = [dict(candidate_key=str(33-j), native_idx=33-j, dispatch_idx=j, bank_row=j)
                for j in reversed(range(34))]
        keys = targets.dispatch_keys(dict(candidates=rows))
        self.assertEqual(keys[:2], ['33', '32'])
        rows[0]['bank_row'] = 0
        with self.assertRaises(ValueError):
            targets.dispatch_keys(dict(candidates=rows))

    def test_active_address_distinct_per_action_and_frame_no_contact_or_aux(self):
        keys = [str(j) for j in range(34)]
        block = np.zeros(34, bool)
        block[[0, 33]] = True
        z = dict(txy=np.array([[0, 6, 6], [0, 2, 4], [1, 6, 6], [48, 623, 359],
                               [48, 12, 0]], np.int16),
                 candidate_keys=np.array(keys, dtype='S2'), source_flags=np.array([1, 1, 3, 1, 2]),
                 edge_d=np.array([0, 0, 0, 1, 33, 33], np.uint8), edge_e=np.array([0, 1, 2, 3, 0, 3]))
        states = [dict(active_count=n) for n in np.bincount(z['edge_d'])]
        t = targets.active_sources(17, z, keys, states, block)
        self.assertEqual(t['source'].dtype, np.int32)
        self.assertEqual(t['source'].tolist(), [[17, 0, 0, 0], [17, 0, 1, 0],
                                                [17, 33, 0, 0], [17, 33, 48, 1559]])
        self.assertEqual(len(t['source_center']), 3)
        self.assertEqual(t['source_noncenter'].tolist(), [[17, 0, 0, 0], [17, 33, 48, 1559]])
        with self.assertRaises(ValueError):
            targets.active_sources(17, z, keys[::-1], states, block)
        z['edge_e'][0] = -1
        with self.assertRaises(ValueError):
            targets.active_sources(17, z, keys, states, block)

    def test_future_point_bounds_dominance_and_disjoint_center_pixel(self):
        # Two measured pixels in patch 53, one edge-only pixel and one older aux.
        upper = np.full((4, 34), .01)
        upper[2:] = -1.
        upper[:2, :6] = [[-.0011, .002, .001, -.001, .0011, .0014],
                         [0., -.002, .003, .1, .01, .1]]
        velocity = np.zeros((34, 2))
        velocity[5] = [.6, .8]
        z = dict(txy=np.array([[48, 18, 18], [48, 23, 12], [48, 19, 18], [42, 18, 18]]),
                 source_flags=np.array([3, 2, 1, 2]), synced_min_m=upper,
                 motion_speed_bound_m_s=np.array([.55, .0, .0, .0]), velocity_xy_m_s=velocity)
        t = targets.future(8, z)
        # Dispatch 2,3 are at the tolerance boundary. 4,5 need the point and body margins.
        self.assertEqual(t['future'][:3].tolist(),
                         [[8, 0, 48, 53, 1], [8, 1, 48, 53, 1], [8, 6, 48, 53, 0]])
        self.assertEqual(t['future'].shape, (30, 5))
        self.assertEqual(t['future_center'][:2, -1].tolist(), [1, 0])
        self.assertEqual(t['future_noncenter'][0].tolist(), [8, 1, 48, 53, 1])
        self.assertEqual(t['future_noncenter'][:, -1].sum(), 1)
        z['synced_min_m'][0, 0] = np.nan
        with self.assertRaises(ValueError):
            targets.future(8, z)

    def test_static_requires_candidate_and_history_link(self):
        site = dict(history_key='h', valid=True, xyxy=[12, 24, 13, 25], frame=32)
        link = dict(history_key='h', dispatch_idx=0, world_evidence_keys=['w'])
        args = (4, 'h', ['k'], [dict(world_count=1)], [True], {'k': link}, {'w': site})
        with self.assertRaises(ValueError):
            targets.fixed_sources(*args, {('different', 'w')})
        data = targets.fixed_sources(*args, {('k', 'w')})
        self.assertEqual(data['static'].tolist(), [[4, 0, 32, 105]])
        self.assertEqual(data['static_center'].shape, (0, 4))
        site['history_key'] = 'other'
        with self.assertRaises(ValueError):
            targets.fixed_sources(*args, {('k', 'w')})

    def test_pinned_member_and_exclusive_output(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            member = root / 'test.json'
            member.write_bytes(b'[]')
            body = (sha256(b'[]').hexdigest() + '  test.json\n').encode()
            (root / 'SHA256SUMS').write_bytes(body)
            with self.assertRaises(ValueError):
                targets.Pack(root)
            with patch.object(targets, 'MANIFEST', sha256(body).hexdigest()):
                pack = targets.Pack(root)
            self.assertEqual(pack.read('test.json'), [])
            member.write_bytes(b'{}')
            with self.assertRaises(ValueError):
                pack.read('test.json')
            out = root / 'out.npz'
            targets.write(out, dict(y=np.array([True])))
            with self.assertRaises(FileExistsError):
                targets.write(out, dict(y=np.array([False])))
            with np.load(out, allow_pickle=False) as z:
                self.assertTrue(z['y'][0])


if __name__ == '__main__':
    unittest.main()

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from experiments.E4_67C11_value import calibration as c


def fixture():
    # A tilted query with collinear translations. Relative orientations alone
    # do not distinguish this pose from an upright common world rotation.
    n = 13
    sine, cosine = np.sin(.21), np.cos(.21)
    gl = np.tile(np.eye(4), (n, 1, 1))
    gl[:, :3, :3] = [[1, 0, 0], [0, sine, -cosine], [0, cosine, sine]]
    gl[:, :3, 3] = np.column_stack([np.arange(n)*.01, np.zeros(n), np.ones(n)])
    poses = np.tile(np.eye(4), (n, 1, 1))
    poses[:, 0, 3] = (np.arange(n)-n+1)*.01
    metadata = dict(camera_to_world=gl, K_rgb=np.diag([400., 400., 1.]), seconds=np.arange(n)/24)
    return metadata, poses, np.array([0., -cosine, -sine])


class Calibration(unittest.TestCase):
    def test_roster_uses_protocol_local_filenames_and_global_indices(self):
        frozen, decoded = [], []
        rows = [dict(protocol='f1_control')]*30 + [dict(protocol='counterfactual')]*90
        for i in range(276):
            row = dict(group=f'H{i:04d}', scene='s', family='F2', split='dev',
                       protocol='main', trial=str(i))
            frozen.append(dict(row, source='HSSD', queue='main_dev'))
            rows.append(dict(row, actions=1 if i < 212 else 34, frames=13, filename=f'main-{i:04d}.npz'))
            decoded.append(dict(trial=str(i), id=row['group'], source='HSSD', task='native',
                                arm='0', split='dev', actions='1', frames='13', clock='c', pose='p',
                                intrinsics='k'))
        rows += [dict(protocol='diverse')]*86
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base/'exit').write_text('0')
            index = c.dump(base/'private.json', rows)
            done = c.dump(base/'done.json', dict(index=index))
            with (patch.object(c, 'A0_DONE', done), patch.object(c, 'catalog', return_value=frozen),
                  patch.object(c, '_rows', return_value=decoded)):
                selected = c.roster(base, base)
                self.assertEqual(len(selected), 212)
                self.assertEqual(selected[0][:2], (120, rows[120]))
                decoded[0]['split'] = 'other'
                with self.assertRaisesRegex(ValueError, 'dev route'):
                    c.roster(base, base)

    def test_axis_and_gauge(self):
        metadata, poses, expected = fixture()
        args = poses, metadata['seconds'], metadata['K_rgb']
        up, residual = c.orientation(metadata, *args)
        np.testing.assert_allclose(up, expected, atol=1e-14)
        self.assertLess(residual, 1e-14)
        # A rigid change in the unobserved world frame preserves all relative poses.
        spin = np.eye(4)
        spin[1:3, 1:3] = [[0., -1.], [1., 0.]]
        metadata['camera_to_world'] = spin @ metadata['camera_to_world']
        other, residual = c.orientation(metadata, *args)
        self.assertGreater(np.linalg.norm(up-other), 1.)
        self.assertLess(residual, 1e-14)

    def test_inconsistent_or_reflected_source_rejected(self):
        for field in ('clock', 'K', 'old_translation', 'reflection', 'nonfinite'):
            m, poses, _ = fixture()
            clock, intrinsics = m['seconds'].copy(), m['K_rgb'].copy()
            if field == 'clock':
                clock[2] += .001
            if field == 'K':
                intrinsics[0, 0] += .01
            if field == 'old_translation':
                m['camera_to_world'][1, 0, 3] += 1e-4
            if field == 'reflection':
                m['camera_to_world'][:, 0] *= -1
            if field == 'nonfinite':
                m['camera_to_world'][3, 2, 3] = np.nan
            with self.subTest(field=field), self.assertRaises(ValueError):
                c.orientation(m, poses, clock, intrinsics)

    def test_route_isolation(self):
        w = Path('/archive/safety/expansion/cpu7')
        self.assertEqual(c.observation_path(w, 'H0012', '0'), Path('/archive/hssd500/pairs/H0012/rawA.npz'))
        self.assertEqual(c.observation_path(w, 'N0001', '1'), w/'routes/N0001/history/B.npz')
        for group, arm in [('H0012', '-1'), ('H../x', '0'), ('P123', '0'), ('X1111', '1')]:
            with self.assertRaises(ValueError):
                c.observation_path(w, group, arm)

    def test_only_route_fields(self):
        record = dict(other={'angles': [8, 9], 'Q': [1]}, angles=[-10, 26], opaque='not "angles": {')
        self.assertEqual(c._camera_route(json.dumps(record)), {'angles': [-10, 26]})
        for extra in [dict(Q=[[1]]), dict(angles=['../../', 3]), dict(angles=[0])]:
            with self.assertRaises(ValueError):
                c._camera_route(json.dumps({**record, **extra}))

    def test_projected_dev_routes(self):
        with TemporaryDirectory() as tmp:
            w = Path(tmp)/'safety/expansion/cpu7'
            x = w.parents[1]/'housing_v3/batch15/ledger500.csv'
            x.parent.mkdir(parents=True)
            groups = {f'X{i:04d}': ['dev', 'F1' if i == 0 else 'F5', f'data/{i}'] for i in range(23)}
            p = {f'P{i:03d}': {'angles': [1, -3]} for i in range(25)}
            lines = ['id,split,family,raw,ignored', 'X1357,other,F1,unrelated,unused']
            for group, row in groups.items():
                lines.append(','.join([group, *row, 'unused']))
            x.write_text('\n'.join(lines))
            for group, pair in p.items():
                path = w.parent/'cpu2/run'/group/'physics.json'
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(dict(pair, extra='unused')))
            jobs = [(i, dict(family=(groups[g][1] if g in groups else 'F2')),
                     dict(id=g, arm='1')) for i, g in enumerate([*groups, *p])]
            with patch.object(c, 'X_ROUTE', c.routing_hash(groups)), patch.object(c, 'P_ROUTE', c.routing_hash(p)):
                c.history_routes(w, jobs)
                self.assertEqual(jobs[0][2]['path'], w.parents[1]/'housing_v3/data/0/long_B.npz')
                self.assertEqual(jobs[1][2]['path'].name, 'main_B.npz')
                self.assertEqual(jobs[-1][2]['path'], w.parent/'cpu2/run/P024/q-3.npz')
                x.write_text('\n'.join(lines).replace('data/1,', 'data/3,'))
                with self.assertRaisesRegex(ValueError, 'changed dev routing'):
                    c.history_routes(w, jobs)

    def test_camera_only(self):
        m, _, _ = fixture()
        m['camera_to_world'] = np.asfortranarray(m['camera_to_world'])
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'history.npz'
            np.savez_compressed(path, **m, unused=np.ones(4))
            opened = []
            original = ZipFile.open

            def traced(z, key, *args, **kwargs):
                opened.append(key)
                return original(z, key, *args, **kwargs)

            with patch.object(ZipFile, 'open', traced):
                actual = c.camera_metadata(path, 13)
            self.assertCountEqual(opened, [key+'.npy' for key in m])
            for key in m:
                np.testing.assert_array_equal(m[key], actual[key])
            with self.assertRaisesRegex(c.Unsupported, 'beyond_query'):
                c.camera_metadata(path, 12)
            np.savez(path, c2w_gl=m['camera_to_world'], K=m['K_rgb'], t_s=m['seconds'])
            proc = c.camera_metadata(path, 13, procthor=True)
            self.assertEqual(c.fingerprint(proc), c.fingerprint(m))

    def test_bound_observation(self):
        m, poses, expected = fixture()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root/'workspace'
            src = c.observation_path(workspace, 'N0001', '1')
            src.parent.mkdir(parents=True)
            np.savez(src, **m)
            cache = root/'main-0010.npz'
            np.savez(cache, camera_cv=poses, t_s=m['seconds'], K_rgb=m['K_rgb'])
            row = dict(sha=c.digest(cache), filename=cache.name, frames=13,
                       calibration=dict(mode='unidentified', up=None))
            route = dict(id='N0001', arm='1', path=src)
            for key, array in (('pose', poses), ('clock', m['seconds']), ('intrinsics', m['K_rgb'])):
                route[key] = hashlib.sha256(array.tobytes()).hexdigest()
            r = c.one(root, 10, row, route)
            np.testing.assert_allclose(r['up'], expected, atol=1e-13)
            self.assertEqual(r['mode'], 'source_pose')
            self.assertEqual(r['metadata_sha'], c.fingerprint(m))
            self.assertIsNone(row['calibration']['up'])
            with self.assertRaisesRegex(ValueError, 'field digest'):
                c.one(root, 10, row, dict(route, clock='invalid'))
            np.savez(src, **dict(m, seconds=np.arange(14)/24))
            unsupported = c.one(root, 10, row, route)
            self.assertEqual((unsupported['mode'], unsupported['reason'], unsupported['up']),
                             ('unsupported', 'metadata_beyond_query', None))

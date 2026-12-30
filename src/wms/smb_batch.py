"""Batch01 P0 trusted-side access. Keep this registry out of the learner process."""
from collections import Counter
import hashlib
import json
import types

import numpy as np

from .smb_batch_streams import _csv, _pinned

PINS = {
    'scoring/membership.csv': '88e9fea0d0df92f9849c0803b902685f714d617665511336cec2663f6d4f00d1',
    'scoring/actions.csv': 'ed6ad38f090e9811d6b16b050e89f8f37fc697d3e2213f632fc3e1fccbc641ed',
    'scoring/YueTao_targets.npz': '435769cb5f77ea1b8788a00dbb408ec5f95a7aa72ef9906432ceaf7af058e333',
    'scoring/J/owners.npz': '2c2829d883202cf9dfa9a36ea5c2161eef5e3804f576d5a9695953866ea6329b',
}
ROUTE = {
    'p0_io.py': '01a9f961f59f40d36594b43b92ba1ef33d721f0e64d2b7637607fa2daf49d727',
    'routes.json': '2b9931a5b42089c97cc29074726dbba28a213990be072d418b60132a3e02fac8',
}
ALLOWED = {'rgb', 'depth_m', 'valid', 'K_rgb', 'camera_cv', 'query_index',
           't_s', 'request_cv', 'request_index', 'prefix_m', 'command_m', 'request_s'}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def family(case):
    for prefix, count, digits in (('F3-', 13, 2), ('A', 100, 3), ('B', 7, 2)):
        if case in {prefix + str(i).zfill(digits) for i in range(1, count+1)}:
            return prefix.strip('-')
    raise KeyError('unregistered batch')


def permission(case, purpose):
    partition = family(case)
    if purpose == 'diagnostic' or (purpose == 'f3_train' and partition == 'F3'):
        return partition
    raise PermissionError('no training extension or independent test route')


def sensor_only(data):
    require(set(data) <= ALLOWED and {'command_m', 'request_cv', 'rgb', 'depth_m'} <= set(data),
            'unexpected channel')
    require(data['request_cv'].shape[0] == 1 and data['command_m'].shape == (3,), 'single plan')
    require(all(type(v) is np.ndarray and v.dtype.kind in 'biuf' and not v.flags.writeable
                for v in data.values()), 'read-only numeric inputs')
    return data


class BatchP0:
    """One membership may alias another. Only observe() returns model inputs."""

    def __init__(self, root, route):
        root, route = root.resolve(strict=True), route.resolve(strict=True)
        files = {k: _pinned(root, k, v) for k, v in PINS.items()}
        loader = {k: _pinned(route, k, v) for k, v in ROUTE.items()}
        self._owner = types.ModuleType('pinned_route_b')
        self._owner.__file__ = str(route/'p0_io.py')
        exec(compile(loader['p0_io.py'], self._owner.__file__, 'exec'), vars(self._owner))
        routes = json.loads(loader['routes.json'])
        actions = list(_csv(files['scoring/actions.csv']))
        self.actions = {r['k']: r for r in actions}
        self.cells = {}
        for row in _csv(files['scoring/membership.csv']):
            case, cell = row['case'], int(row['cell'])
            tag = family(case)
            key = (case, cell)
            r = self.actions[row['k']]
            require(key not in self.cells and 0 <= cell < (102 if tag == 'F3' else 4),
                    'unknown or duplicate cell')
            require((row['h'], row['slot'], row['native']) ==
                    (r['history'], r['dispatch'], r['native']), 'candidate crosswalk')
            require(routes[row['h']]['split'] == 'train' and r['execution'] == 'NOT_EXECUTED',
                    'split or executed command')
            self.cells[key] = row
        require(len(self.actions) == len(actions) == 1578 and len(self.cells) == 1754
                and {m['k'] for m in self.cells.values()} == self.actions.keys(), 'edition counts')
        self.f3 = [self.cells[f'F3-{i:02d}', c] for i in range(1, 14) for c in range(102)]
        require(all(int(m['slot']) == i % 34 for i, m in enumerate(self.f3))
                and len({m['k'] for m in self.f3}) == 1326, 'F3 position')

    def observe(self, case, cell, *, purpose):
        permission(case, purpose)
        if type(cell) is not int:
            raise TypeError('integer cell required')
        m = self.cells[case, cell]
        return sensor_only(self._owner.read(m['h'], int(m['slot'])))

    def index(self):
        for row in self.cells.values():
            r = self.actions[row['k']]
            yield dict(**row, parent=r['parent'], support=r['floor'], role=r['role'],
                       split='f3_train' if family(row['case']) == 'F3' else 'diagnostic',
                       independent_test=False)

    def verify_observations(self):
        # One full natural history per source and a separate extended instruction.
        report = {}
        for case, cell in [('F3-01', 0), ('A001', 0), ('B01', 0), ('B01', 1)]:
            obs = self.observe(case, cell, purpose='diagnostic')
            command = json.loads(self.actions[self.cells[case, cell]['k']]['command_cv_m'])
            require(np.allclose(command, obs['command_m'], rtol=0, atol=1e-7), 'wrong dispatch')
            report[f'{case}.{cell}'] = dict(frames=len(obs['rgb']), fields=sorted(obs),
                                           sensor_sha256=hashlib.sha256(obs['rgb'].tobytes()).hexdigest())
        return report

    def stats(self):
        pools = {t: [m['k'] for m in self.cells.values() if family(m['case']) == t]
                 for t in ('F3', 'A', 'B')}
        return dict(counts={k: [len(x), len(set(x))] for k, x in pools.items()},
                    overlap_a_f3=len(set(pools['A']) & set(pools['F3'])),
                    unique=len(self.actions), parents=len({r['parent'] for r in self.actions.values()}),
                    histories=len({r['history'] for r in self.actions.values()}),
                    classes=dict(Counter(r['label'] for r in self.actions.values())),
                    floor=dict(Counter(r['floor'] for r in self.actions.values())))

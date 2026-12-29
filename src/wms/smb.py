"""SafeMoveBench dev interface. Keep the catalog in a trusted dispatcher.

Only send the returned arrays across the model boundary. This is a data
contract, not an OS sandbox for arbitrary code with dataset access.
"""
from collections import Counter
from pathlib import Path

import numpy as np

from . import safemove, smb_counterfactual, smb_diverse, smb_frozen
from .safemove import require


ROUTES = {'main': smb_frozen, 'f1_control': smb_frozen, 'diverse': smb_diverse,
          'counterfactual': smb_counterfactual}
SIZES = {'train': dict(main=1048, f1_control=120, diverse=234, counterfactual=231),
         'dev': dict(main=276, f1_control=30, diverse=86, counterfactual=90)}
PLAN = {'request_index', 'query_index', 'request_cv'}


def paths(actions, steps):
    """Straight-line proposals starting at the query, never actual observations."""
    p = np.tile(np.eye(4), (len(actions), steps, 1, 1))
    p[:, :, :3, 3] = actions[:, None, :] * np.linspace(0., 1., steps)[None, :, None]
    return p


def checked(payload, protocol, depth):
    x = dict(payload)
    dynamic = protocol in ('diverse', 'counterfactual')
    bank = 'actions_m' in x
    require(protocol in ROUTES and type(depth) is bool, 'explicit route and channels')
    if dynamic:
        allowed = {'actions_m', 'rgb', 'camera_cv', 'K_rgb', 't_s'}
        if depth:
            allowed.update(('depth_m', 'valid'))
        require(set(x) == allowed, 'dynamic fields')
    else:
        require(PLAN <= x.keys(), 'missing native plan')
    safemove.validate({k: v for k, v in x.items() if k not in PLAN}, depth=depth, bank=bank)
    n = len(x['rgb'])
    a = x['actions_m'] if bank else x['command_m'][None]
    if dynamic:
        require(n == 49 and np.allclose(x['t_s'], np.arange(49)/24, atol=1e-6, rtol=0),
                'native dynamic clock')
        # Use the actual CF sweep time grid. Diverse uses its native 13 planned poses.
        steps = 121 if protocol == 'counterfactual' else 13
        x.update(request_cv=paths(a, steps), query_index=np.array(n-1),
                 request_index=np.arange(steps))
    require(all(isinstance(x[k], np.ndarray) and x[k].dtype.kind in 'iuf'
                and np.isfinite(x[k]).all() for k in PLAN), 'numeric proposals')
    p = x['request_cv']
    require(p.ndim == 4 and p.shape[0] == len(a) and p.shape[1] > 1 and p.shape[2:] == (4, 4)
            and np.allclose(p[:, 0], np.eye(4)) and np.allclose(p[:, :, 3], [0, 0, 0, 1])
            and np.allclose(p[:, -1, :3, 3], a+x.get('prefix_m', 0), atol=1e-5), 'path')
    require(x['query_index'].shape == () and x['query_index'] == n-1
            and np.array_equal(x['request_index'], np.arange(p.shape[1])), 'query clock')
    if protocol == 'counterfactual':
        x['request_s'] = np.linspace(0., 1., p.shape[1])
    for v in x.values():
        v.setflags(write=False)
    return x


class Development:
    """No holdout mode. No implicit split. IDs and private metadata stay here."""

    def __init__(self, root, *, split):
        require(split in SIZES, 'train or dev required')
        self.root = Path(root).resolve(strict=True)
        self.split = split
        rows = [r for module in (smb_frozen, smb_diverse, smb_counterfactual)
                for r in module.catalog(self.root, split)]
        require(Counter(r['protocol'] for r in rows) == SIZES[split], 'development roster')
        self._rows = {r['trial']: r for r in rows}
        require(len(rows) == len(self._rows) and all(r['split'] == split for r in rows),
                'duplicate or out-of-split request')

    def roster(self, protocol):
        require(protocol in ROUTES, 'unsupported protocol')
        # Routing fields only. Arm identities, physical targets and metadata
        # carrying target rank are never exported, even by this subset view.
        return tuple({k: r[k] for k in ('group', 'trial', 'scene', 'family', 'split', 'protocol')}
                     for r in self._rows.values() if r['protocol'] == protocol)

    def read(self, protocol, trial, *, depth):
        require(protocol in ROUTES and type(depth) is bool, 'explicit route and channels')
        r = self._rows.get(trial)
        require(r is not None and r['protocol'] == protocol and r['split'] == self.split,
                'wrong trial, protocol or split')
        return checked(ROUTES[protocol].load(self.root, r, depth=depth), protocol, depth)


def single_action(x, index):
    """Copy one proposal only. No array alias to the other candidate poses."""
    p = x['request_cv']
    require(type(index) is int and 0 <= index < len(p), 'candidate index')
    if 'command_m' in x:
        require(index == 0 and len(p) == 1, 'single action')
        return dict(x)
    y = {k: v for k, v in x.items() if k not in ('actions_m', 'request_cv')}
    y['request_cv'] = p[index:index+1].copy()
    y['command_m'] = x['actions_m'][index].copy()
    y['command_m'].setflags(write=False)
    y['request_cv'].setflags(write=False)
    return y


def main():
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--split', choices=tuple(SIZES), required=True)
    parser.add_argument('--protocol', choices=tuple(ROUTES), required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--roster', action='store_true', help='trusted dispatcher only')
    selection.add_argument('--trial')
    parser.add_argument('--depth', action='store_true')
    parser.add_argument('--action', type=int, help='return just this served candidate')
    args = parser.parse_args()
    dev = Development(args.root, split=args.split)
    if args.roster:
        require(not args.depth and args.action is None, 'roster takes no view options')
        for r in dev.roster(args.protocol):
            print(json.dumps(r, sort_keys=True))
        return
    require(not sys.stdout.isatty(), 'redirect numerical output to a private file or pipe')
    x = dev.read(args.protocol, args.trial, depth=args.depth)
    if args.action is not None:
        x = single_action(x, args.action)
    np.savez(sys.stdout.buffer, **x)


if __name__ == '__main__':
    main()

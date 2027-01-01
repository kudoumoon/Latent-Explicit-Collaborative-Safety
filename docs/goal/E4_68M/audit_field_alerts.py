"""Read-only reconstruction of the M72 report from sealed development arrays."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def read(folder, key, sha):
    raw = (folder/'done.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError('wrong input version')
    with (folder/key).open('rb') as fp:
        total = hashlib.sha256()
        for chunk in iter(lambda: fp.read(2**20), b''):
            total.update(chunk)
    if total.hexdigest() != json.loads(raw)['files'][key]:
        raise ValueError(key)
    return np.load(folder/key, allow_pickle=False)


def audit(job, site, bank):
    with read(job, 'physical.npz', '35836dc09535d1d6cd4b829545c8bfab3980567968abd4a94502b7f523e30d5f') as z, read(site, 'sites.npz', 'ab7b162755b56ecdeb1a19a40a439448bd43851217f53d9bee6a0f6506913812') as s:
        h, a, k, _ = z['swaps'].T
        if not np.array_equal(z['swaps'], s['swap']):
            raise ValueError('pair identity')
        p = (s['upper_m'][h, a] < -.001) & (s['lower_m'][k, a] > .001)
        n = (s['lower_m'][h, a] > .001) & (s['lower_m'][k, a] > .001)
        left, right = z['full'][h, a], z['full'][k, a]
        score = z['local'][0]
        delta = score[h, a]-score[k, a]
        gap = left-right
        plain = z['plain'][h, a]-z['plain'][k, a]
        for label, mask in [('P', p), ('N', n)]:
            diff = (delta*mask).sum(-1)
            p1, p2 = left-diff, right+diff
            print(label, 'original and swapped ranks', sum(gap > 0.), sum(p1 > p2))
            for i in np.flatnonzero(((gap > 0.) != (plain > 0.)) | ((p1 >= 0.) != (left >= 0.)) |
                                   ((p2 >= 0.) != (right >= 0.))):
                total = delta[i].sum()
                print(h[i], k[i], a[i], 'geometry, content, before, after',
                      np.round([gap[i]-total, total, left[i], right[i], p1[i], p2[i]], 6))
        print('unique dangerous endpoints', len(set(zip(h, a))),
              len({(i, j) for i, j, b in zip(h, a, z['alt']) if b >= 0}))
        with read(bank, 'cases.npz', '1b710e956efcc1b4b7ca07e44cac8120d1355e48d431856acd51f0a4703683d0') as parent:
            valid = parent['valid'][:39]
        top = z['shifted_top']
        dest = np.where((top >= 0) &
                        (np.take_along_axis(s['upper_m'], np.maximum(0, top[..., None]), 2)[..., 0] < -.001))
        active, direct = 0, 0
        for i, j in zip(*dest):
            keep = np.flatnonzero(valid[i])
            idx = np.flatnonzero(keep == top[i, j]).item()
            src = np.roll(keep, len(keep)//2)[idx]
            active += int(s['masks_active'][i, src])
            direct += int(s['upper_m'][i, j, src] < -.001)
        print('shifted hit, active source, penetrating source', len(dest[0]), active, direct)
        for sl in [slice(39), slice(39, None)]:
            y = z['active_block'][sl]
            old, new = z['plain'][sl] >= 0., z['full'][sl] >= 0.
            print('gain/loss', int((y & ~old & new).sum()), int((y & old & ~new).sum()))


if __name__ == '__main__':
    audit(*map(Path, sys.argv[1:]))

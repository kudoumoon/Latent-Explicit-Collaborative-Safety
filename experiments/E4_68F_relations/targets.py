"""Private, offline supervision for F3-joint-2.0. Never use these keys to select model inputs.

Dense axes are sample order, lineage order (flattened), then actual dispatch.
gap / gap_upper bound the physical minimum in metres. Sparse rows start with
(history, dispatch, frame, patch). source and static are BLOCK first-touch
proxies, kept separate. future adds a point-relation bit for measured frame-48
auxiliary sites. Missing addresses are unsupervised. A locally clear point
does not certify an entire patch or an action. The center / noncenter views
recompute each reduction from disjoint pixels, so their patch sets may overlap.
"""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


MANIFEST = 'a02d239cd309140d9d1120d7196e18537b7b3547a11836c84b34219b0789171c'
DISPATCHES = 34
PATCHES = 30 * 52
TOL = .001


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


class Pack:
    """Verify each consumed member against the previously accepted training manifest."""

    def __init__(self, root):
        self.root = root
        body = (root / 'SHA256SUMS').read_bytes()
        require(sha256(body).hexdigest() == MANIFEST, 'F3 training manifest')
        self.hashes = {line[66:]: line[:64] for line in body.decode().splitlines()}

    @contextmanager
    def member(self, name):
        expected = self.hashes[name]
        with (self.root / name).open('rb') as f:
            digest = sha256()
            for chunk in iter(lambda: f.read(1 << 20), b''):
                digest.update(chunk)
            require(digest.hexdigest() == expected, 'checksum: ' + name)
            f.seek(0)
            yield f

    def read(self, name):
        with self.member(name) as f:
            return json.load(f)


def indexed(items, key):
    result = {r[key]: r for r in items}
    require(len(result) == len(items), 'duplicate ' + key)
    return result


def dispatch_keys(request):
    bank = sorted(request['candidates'], key=lambda r: r['dispatch_idx'])
    require(len(bank) == DISPATCHES and all(r['bank_row'] == r['dispatch_idx'] == j
            for j, r in enumerate(bank)), 'dispatch permutation')
    keys = [r['candidate_key'] for r in bank]
    require(len(set(keys)) == DISPATCHES, 'duplicate candidate')
    return keys


def physical(rows):
    lo, hi = np.asarray([r['gap_m'] for r in rows], dtype=np.float64).T
    require(np.isfinite([lo, hi]).all() and (lo <= hi).all(), 'physical interval')
    y = hi < -TOL
    contact = (lo >= -TOL) & (hi <= TOL)
    free = lo > TOL
    labels = np.array([r['labels']['lecs'] for r in rows])
    require((y | free | contact).all() and np.array_equal(labels, np.where(
            y, 'BLOCK', np.where(contact, 'CONTACT', 'FREE'))), 'physical classification')
    return dict(y=y, contact=contact, gap=lo, gap_upper=hi)


def views(txy):
    require(txy.shape[1:] == (3,) and np.issubdtype(txy.dtype, np.integer)
            and (txy >= 0).all() and (txy < [49, 624, 360]).all(), 'invalid (frame,x,y)')
    _, x, y = txy.T
    center = (x % 12 == 6) & (y % 12 == 6)
    patch = y // 12 * 52 + x // 12
    for suffix, mask in [('', np.ones(len(x), bool)), ('_center', center),
                         ('_noncenter', ~center)]:
        yield suffix, mask, patch[mask]


def sources(name, h, dispatch, txy):
    out = {}
    for suffix, mask, patch in views(txy):
        frame = txy[mask, 0]
        flat = (dispatch[mask].astype(np.int32) * 49 + frame) * PATCHES + patch
        addresses, p = np.divmod(np.unique(flat), PATCHES)
        d, t = np.divmod(addresses, 49)
        out[name + suffix] = np.column_stack((np.full_like(d, h), d, t, p)).astype(np.int32)
    return out


def future(h, z):
    txy = z['txy']
    pick = (txy[:, 0] == 48) & ((z['source_flags'] & 2) != 0)
    upper = z['synced_min_m'][pick]
    speed = z['motion_speed_bound_m_s'][pick, None]
    agent = np.linalg.norm(z['velocity_xy_m_s'], axis=1)
    # F3 uses 1,921 samples spanning one second, plus 6 micrometres numerical slack.
    lower = upper - ((speed + agent) / 3840 + 6e-6)
    require(pick.any() and len(np.unique(txy[pick], axis=0)) == pick.sum()
            and upper.shape == (pick.sum(), DISPATCHES) and np.isfinite(lower).all()
            and (speed >= 0).all(), 'auxiliary site or motion bound')
    out = {}
    for suffix, mask, p in views(txy[pick]):
        patches, row = np.unique(p, return_inverse=True)
        lo = np.full((len(patches), DISPATCHES), np.inf)
        hi = np.full_like(lo, np.inf)
        np.minimum.at(lo, row, lower[mask])
        np.minimum.at(hi, row, upper[mask])
        positive = hi < -TOL
        negative = lo > TOL
        d, k = np.nonzero((positive | negative).T)
        out['future' + suffix] = np.column_stack((
            np.full_like(d, h), d, np.full_like(d, 48), patches[k], positive[k, d]
        )).astype(np.int32)
    return out


def active_sources(h, z, keys, states, block):
    require(z['candidate_keys'].astype(str).tolist() == keys, 'relation dispatch order')
    d, e = z['edge_d'], z['edge_e']
    txy = z['txy']
    require(d.shape == e.shape and ((d >= 0) & (d < DISPATCHES)).all()
            and ((e >= 0) & (e < len(txy))).all(), 'edge index')
    require(np.array_equal(np.bincount(d, minlength=DISPATCHES),
                           [s['active_count'] for s in states])
            and ((z['source_flags'][e] & 1) != 0).all(), 'active proxy linkage')
    matched = block[d]
    return sources('source', h, d[matched], txy[e[matched]])


def fixed_sources(h, history, keys, states, block, links, sites, pairs):
    rows = []
    for j, key in enumerate(keys):
        link = links[key]
        ids = link['world_evidence_keys']
        require(link['history_key'] == history and link['dispatch_idx'] == j
                and len(ids) == states[j]['world_count'], 'fixed proxy linkage')
        for ek in ids:
            site = sites[ek]
            x, y, right, bottom = site['xyxy']
            require((key, ek) in pairs and site['valid'] and site['history_key'] == history
                    and right == x + 1 and bottom == y + 1, 'fixed proxy pixel')
            if block[j]:
                rows.append((j, site['frame'], x, y))
    edges = np.asarray(rows, dtype=np.int32).reshape(-1, 4)
    return sources('static', h, edges[:, 0], edges[:, 1:])


def sample(pack, i):
    folder = f'Sample_{i:06d}/'
    lineage = pack.read(folder + 'metadata/lineage.json')['histories']
    requests = indexed(pack.read(folder + 'actions/request.json')['requests'], 'history_key')
    require(len(lineage) == len(requests) == 3, 'triplet')
    scoring = folder + 'scoring/'
    truth = indexed(pack.read(scoring + 'physical_truth.json')['rows'], 'candidate_key')
    state = indexed(pack.read(scoring + 'evidence_state.json')['rows'], 'candidate_key')
    evidence = pack.read(scoring + 'evidence.json')
    links = indexed(evidence['contact_links'], 'candidate_key')
    sites = indexed(evidence['world_observations'], 'evidence_key')
    pairs = {(r['candidate_key'], r['evidence_key']) for r in evidence['world_links']}
    require(len(truth) == 3 * DISPATCHES and truth.keys() == state.keys() == links.keys(),
            'candidate roster')
    for offset, entry in enumerate(lineage):
        history = entry['history_key']
        req = requests[history]
        require(entry['family'] == 'F3' and entry['split'] == 'train'
                and entry['query_frame'] == 48 and entry['request_key'] == req['request_key'],
                'training lineage')
        h = 3 * (i - 1) + offset
        keys = dispatch_keys(req)
        states = [state[k] for k in keys]
        require(all(s['history_key'] == history and s['dispatch_idx'] == j
                    for j, s in enumerate(states)), 'state join')
        data = physical([truth[k] for k in keys])
        data.update(fixed_sources(h, history, keys, states, data['y'], links, sites, pairs))
        with pack.member(scoring + f'relations/{history}.npz') as f, np.load(
                f, allow_pickle=False) as z:
            data.update(active_sources(h, z, keys, states, data['y']))
            data.update(future(h, z))
        yield data


def build(root):
    pack = Pack(root)
    records = [r for i in range(1, 14) for r in sample(pack, i)]
    data = {key: (np.stack if records[0][key].ndim == 1 else np.concatenate)(
        [r[key] for r in records]) for key in records[0]}
    require(data['y'].shape == (39, 34) and data['y'].sum() == 345
            and data['contact'].sum() == 4, 'sealed F3 denominators')
    return data


def write(path, data):
    with path.open('xb') as f:
        np.savez_compressed(f, **data)


if __name__ == '__main__':
    root, output = map(Path, sys.argv[1:])
    arrays = build(root)
    write(output, arrays)
    print(json.dumps(dict(block=int(arrays['y'].sum()), contact=int(arrays['contact'].sum()),
                          shapes={k: v.shape for k, v in arrays.items()})))

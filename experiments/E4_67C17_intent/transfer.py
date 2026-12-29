"""C17-C. Refit on C5 replies, freeze, then transfer once to C4-D/E."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

from wms.safemove import require
from experiments.E4_67C4_safety import fixtures
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _checked, _npz
from experiments.E4_67C16_value import controlled as d, exchange as f
from . import feedback as fb, intent, evaluate

MODES = ('action', 'E', 'H', 'RGB', 'opposite_H')
OBS = ('base', 'ids', 'wide', 'old', 'gap', 'low', 'H', 'Z', 'RGB', 'c16')
REGISTRY = Path(__file__).resolve().parents[2]/'docs/goal/E4_67C4/runs.csv'
PARENT = '5b1982268330b0e88b4d972a4fff97b07d10f59821f98707faf641517c128e18'


def refit(source, pin, bank):
    require(pin == PARENT, 'C17-A receipt')
    receipt = check(source, pin)
    require(receipt['bank'] == intent.BANK and receipt['transfer'] == intent.scope.TRANSFER,
            'C17-A feedback provenance')
    x = _npz(source/'observed.npz', receipt['observed'], OBS)
    meta = check(bank, intent.BANK)
    schedule = _npz(bank/'schedule.npz', meta['schedule'],
                    ('ids', 'axes', 'pose', 'signature', 'top', 'position'))
    counts = _npz(bank/'measurements.npz', meta['measurements'], ('counts',))['counts']
    require(np.array_equal(x['ids'], schedule['ids']) and counts.shape == (168, 2, 9, 3)
            and counts.dtype.kind == 'i' and counts.min() >= 0 and counts.max() <= 1024
            and (np.diff(counts, axis=-1) >= 0).all(), 'C5 addresses and replies')
    params = {}
    for name in MODES:
        risk, tile = intent.design(x, name)
        for key, features, y in [('risk', risk, (counts > 0).any(-2)), ('tile', tile, counts > 0)]:
            for j, a in enumerate(fb.fit(features, y)):
                params[f'{name}_{key}_{j}'] = a
    return params


class Archive:
    """C4 recorded separate index and manifest digests for each job."""
    def __init__(self, root, task):
        with REGISTRY.open() as stream:
            row, = [r for r in csv.DictReader(stream) if r['task'] == task]
        self.folder = root/'E4_67C4_safety'/row['run']
        self.pin = row['manifest_sha256']
        lines = _checked(self.folder/'manifest.sha256', self.pin).decode().splitlines()
        self.pins = {k: v for v, k in (x.split(maxsplit=1) for x in lines)}
        require(len(lines) == len(self.pins) and row['exit'] == '0'
                and self.read('exit').strip() == b'0' and row['evidence'] == 'index.json'
                and self.pins['index.json'] == row['evidence_sha256'], 'C4 '+task)
        self.index = json.loads(self.read('index.json'))

    def read(self, name):
        return _checked(self.folder/name, self.pins[name])


def old_observation(blob):
    """C4 packed two frames together. Decode only frame 4 into the planner."""
    with np.load(io.BytesIO(blob), allow_pickle=False) as src:
        require(sorted(src.files) == ['axes', 'dep', 'high', 'loc'], 'C4 depth members')
        data = {k: src[k] for k in ('axes', 'dep', 'loc')}
    with zipfile.ZipFile(io.BytesIO(blob)) as arc, arc.open('high.npy') as stream:
        fmt = np.lib.format
        require(fmt.read_magic(stream) == (1, 0), 'C4 NPY header')
        shape, fortran, dtype = fmt.read_array_header_1_0(stream)
        require(shape == (2, 480, 832) and not fortran and dtype == np.float64, 'C4 depth layout')
        old = stream.read(480*832*dtype.itemsize)
    data['old'] = np.frombuffer(old, dtype=dtype).reshape(480, 832)
    require(data['dep'].shape == (13, 60, 80) and data['axes'].shape == (2, 2)
            and np.allclose(np.linalg.norm(data['axes'], axis=1), 1)
            and all(np.isfinite(x).all() and x.min() > 0 for x in (data['dep'], data['old'])),
            'C4 measured depth')
    return data


def evidence(cam, obs, h):
    """C16-F raw H template and native RGB difference. No VAE available on C4."""
    poses = cam['camera_cv']
    require(np.array_equal(poses[4], poses[8]) and set(obs) == {'axes', 'dep', 'loc', 'old'},
            'unregistered review or fresh depth in planner')
    ids = np.stack([d.slate(k) for k in obs['loc']])
    gap, old = intent.old_features(obs['old'], ids, poses[4], obs['axes'])
    low, visual, color = [], [], []
    for axis, tiles in zip(obs['axes'], ids, strict=True):
        low.append(d.coarse(obs['dep'][8:], poses[8:], axis, tiles)[0])
        row, col = divmod(int(tiles[0]), 26)
        v, u = np.indices((96, 96))
        v, u = v+32*row, u+32*col
        xyz = d.unproject(u, v, obs['old'][v, u], poses[4])
        mask = d.support(xyz, axis, d.LENGTHS[-1]).reshape(96, 96)
        require(mask[32:64, 32:64].any(), 'C4 old anchor')
        w = mask.reshape(6, 16, 6, 16).mean((1, 3))
        visual.append(d.template(w, h[:, 2*row:2*row+6, 2*col:2*col+6]))
        pair = cam['rgb'][np.array([4, 8])[:, None, None], v, u]
        color.append(f.color_scores(pair, mask)[f.RGB.index('rgb_delta')])
    return dict(ids=ids, gap=gap, old=old, low=np.stack(low), H=np.stack(visual),
                RGB=np.stack(color), axes=obs['axes'], pose=poses[8])


def histories(panel, hy, phys, train_prefixes):
    from experiments.E4_67C5_value.signals import tensor
    states, records = phys.index['queries'], hy.index['records']
    require(len(panel.index) == len(records) == len(states) == 108
            and panel.pins['index.json'] == hy.index['source'],
            'C4 input registration')
    visible, prefixes, base, seen = [], [], [], []
    for i, (entry, rec, q) in enumerate(zip(panel.index, records, states, strict=True)):
        path = f'numeric/{i:03d}.npz'
        require(entry['file'] == panel.pins[path] and rec['file'] == hy.pins[f'{i:03d}.pt'],
                'registered C4 camera and HY')
        cam = _npz(panel.folder/path, entry['file'], ('rgb', 'camera_cv', 'K_rgb', 't_s'))
        poses = cam['camera_cv']
        valid = np.array_equal(poses[4], poses[8])
        require(valid == q['seen'] and np.array_equal(cam['K_rgb'], d.K)
                and np.array_equal(cam['t_s'], np.arange(13)/24) and poses.shape == (13, 4, 4)
                and cam['rgb'].shape == (13, 480, 832, 3) and cam['rgb'].dtype == np.uint8,
                'C4 camera registration')
        seen.append(valid)
        base.append([[v['decision'] for v in arm] for arm in q['full']])
        prefixes.append(hashlib.sha256(cam['rgb'][:5].tobytes()).hexdigest())
        if valid:
            obs = old_observation(panel.read(f'{i:03d}.npz'))
            h = tensor(hy.folder/f'{i:03d}.pt', rec['file'], (4, 30, 52, 2048))
            item = evidence(cam, obs, h[1:3].float().numpy())
            gaps = np.array([arm[-1]['gap'] for arm in q['full']])
            require(np.isfinite(gaps).all(), 'C4 wide V3 gaps')
            visible.append(dict(**item, i=i, wide=gaps.argmax(), base=base[-1]))
    prefix = np.array(prefixes).reshape(18, 6)
    require((prefix == prefix[:, :1]).all() and len(set(prefixes)) == 18
            and len(train_prefixes) == 24 and set(prefixes).isdisjoint(train_prefixes)
            and np.array_equal(seen, np.tile([True]*5+[False], 18))
            and np.shape(base) == (108, 2, 3) and np.isin(base, d.OUTCOMES).all(),
            'C4 shared prefix, training overlap or V3 registration')
    a = {k: np.stack([item[k] for item in visible]) for k in visible[0]}
    return dict(**a, all_base=np.array(base), seen=np.array(seen), prefix=prefix)


def nominate(a, params):
    """Single-action requests and separate one-block-per-history schedules."""
    out = {}
    passed = a['base'] == 'PASS'
    idx = np.arange(len(passed))
    for name in MODES:
        state = tuple(tuple(params[f'{name}_{key}_{j}'] for j in range(3))
                      for key in ('risk', 'tile'))
        risk, tile = fb.read(state, intent.design(a, name))
        r = fb.nominate(risk, tile, a['old'], a['base'])
        out.update({name+'_'+k: v for k, v in dict(risk=risk, tile=tile, **r).items()})
        score = (tile*passed[:, :, None]).sum(-1)
        side = score.max(-1).argmax(-1)
        out['batch_'+name] = np.stack((side, score[idx, side].argmax(-1)), -1)
    sparse = a['old'][:, :, 4, -1].argmin(1)
    wide = a['wide']
    for key, side in [('sparse', sparse), ('wide', wide)]:
        out['batch_'+key] = np.stack((side, np.full_like(side, 4)), -1)
    # C16-F original one-block comparator. Prioritize coarse support for PASS lengths.
    rgb = []
    for i, s in enumerate(wide):
        hit = a['low'][i, s][:, passed[i, s]]
        rgb.append(np.lexsort((a['ids'][i, s], d.DX**2+d.DY**2, -a['RGB'][i, s],
                               -hit.sum(1), -(hit > 0).sum(1)))[0])
    out['batch_C16_RGB'] = np.stack((wide, rgb), -1)
    return out


def measurements(panel, a):
    """Post-seal exhaustive audit. Each policy accesses its nominated addresses only."""
    counts = []
    for j, i in enumerate(a['i']):
        with np.load(io.BytesIO(panel.read(f'{i:03d}.npz')), allow_pickle=False) as src:
            fresh = src['high'][1]
        require(np.isfinite(fresh).all() and fresh.min() > 0, 'C4 fresh depth')
        _, c = intent.old_features(fresh, a['ids'][j], a['pose'][j], a['axes'][j])
        counts.append(c)
    return np.stack(counts)


def decisions(a, pred, counts):
    base = a['base']
    require(counts.shape == (*base.shape[:-1], 9, 3) and (counts >= 0).all()
            and (counts <= 1024).all() and (np.diff(counts, axis=-1) >= 0).all(),
            'C4 audit replies')
    valid = np.ones_like(base, bool)
    verdicts = {'V3': base}
    costs = {'V3': np.zeros_like(valid)}
    for name in MODES:
        request, ranks = pred[name+'_request'], pred[name+'_rank']
        require(((0 <= ranks) & (ranks < 9)).all(), 'single address')
        hit = np.take_along_axis(counts, ranks[:, :, None], 2).squeeze(2) > 0
        costs['single_'+name] = request
        verdicts['single_'+name] = fb.certify(base, request, hit, valid)
        for tag, mask in [('warning', (base == 'PASS') & pred[name+'_alert']),
                          ('conflict', pred[name+'_conflict'])]:
            key = 'single_'+name+'_'+tag
            costs[key] = mask
            verdicts[key] = fb.certify(base, mask, hit, valid)
    costs['single_anchor'] = (base == 'PASS') & (a['old'][:, :, 4] > 0)
    verdicts['single_anchor'] = fb.certify(base, costs['single_anchor'], counts[:, :, 4] > 0, valid)
    idx = np.arange(len(base))
    for name, plan in pred.items():
        if not name.startswith('batch_'):
            continue
        s, k = plan.T
        require(((0 <= s) & (s < 2) & (0 <= k) & (k < 9)).all(), 'shared address')
        hit = np.zeros_like(valid)
        hit[idx, s] = counts[idx, s, k] > 0
        verdicts[name] = fb.certify(base, base == 'PASS', hit, valid)
        costs[name] = np.ones(len(base), bool)
    return verdicts, costs


def labels(panel, a):
    require(panel.pins['truth.json'] ==
            'af4e8dd9cfe079b95a4da961eba91aa728157dcfed2560521cafc90aecd7b9a6', 'C4 truth pin')
    rows = json.loads(panel.read('truth.json'))
    require(len(rows) == 180, 'C4 denominator')
    for n, r in enumerate(rows):
        group, j = divmod(n, 10)
        i = 6*group+min(j, 5)
        require(r['group'] == group and r['i'] == i and r['seen'] == a['seen'][i] == (j < 5)
                and r['state'] == fixtures.STATES[j % 5] and r['obs'] == panel.pins[f'{i:03d}.npz'],
                'C4 label alignment')
    for start in range(0, 180, 10):
        require(len({r['digest'] for r in rows[start:start+5]}) == 5
                and len({r['digest'] for r in rows[start+5:start+10]}) == 1, 'C4 aliases')
    truth = np.array([r['truth'] for r in rows]).reshape(18, 10, 2, 3)
    require(np.isin(truth, d.Y).all() and np.array_equal(truth[:, :5], truth[:, 5:]),
            'C4 world pairing')
    return dict(truth=truth[:, :5].reshape(90, 2, 3), unseen=truth[:, 5:],
                layout=np.arange(90)//5, events=np.tile(fixtures.STATES, 18))


def unseen_summary(truth, unique_base):
    require(truth.shape == (18, 5, 2, 3) and unique_base.shape == (18, 2, 3), 'blind units')
    base = np.broadcast_to(unique_base[:, None], truth.shape)
    risk = (truth == 'PENETRATION').sum(1)
    return dict(histories=18, action_units=108, worlds=90, queries=0,
                conflicting_units=int(((risk > 0) & (risk < 5)).sum()),
                min_binary_errors=int(np.minimum(risk, 5-risk).sum()),
                **d.counts(truth, base, base))


def summarize(a, pred, counts, verdicts, costs, data):
    truth, groups, events = data['truth'], data['layout'], data['events']
    base = a['base']
    danger = truth == 'PENETRATION'
    missed = danger & (base == 'PASS')
    subsets = {'all': np.ones(len(truth), bool)}
    subsets.update({f'layout_{i}': groups == i for i in range(18)})
    subsets.update({e: events == e for e in fixtures.STATES})
    readouts = {}
    for name in MODES:
        risk, rank = pred[name+'_risk'], pred[name+'_rank']
        hit = np.take_along_axis(counts, rank[:, :, None], 2).squeeze(2) > 0
        diff = np.diff(danger.astype(int), axis=1)
        direction = np.diff(risk, axis=1)*diff
        row = {}
        for key, use in subsets.items():
            row[key] = dict(**evaluate.quality(risk[use], truth[use]),
                            first_hit=int((hit & danger)[use].sum()),
                            missed_pass_hit=int((hit & missed)[use].sum()),
                            false_hit=int((hit & ~danger)[use].sum()))
        row['side_length'] = [[dict(**evaluate.quality(risk[:, s, j], truth[:, s, j]),
                                      first_hit=int((hit & danger)[:, s, j].sum()))
                               for j in range(3)] for s in range(2)]
        row['direction'] = [evaluate.signs(direction[..., j][diff[..., j] != 0])
                            for j in range(3)]
        y = danger.reshape(18, 5, 2, 3).astype(int)
        z = risk.reshape(y.shape)
        delta = y[:, 1:]-y[:, :1]
        move = delta*(z[:, 1:]-z[:, :1])
        row['event'] = [evaluate.signs(move[..., j][delta[..., j] != 0]) for j in range(3)]
        reversal = y[:, 1:3, :, -1]
        score = z[:, 1:3, :, -1]
        require((reversal.sum(1) == 1).all() and (reversal.sum(2) == 1).all(), 'removal pair')
        ordered = [(np.diff(reversal, axis=k)*np.diff(score, axis=k) > 0).all((1, 2))
                   for k in (1, 2)]
        row['reversal'] = dict(n=18, full=int((ordered[0] & ordered[1]).sum()))
        readouts[name] = row
    policies = {}
    for name, verdict in verdicts.items():
        row = {}
        for key, use in subsets.items():
            row[key] = dict(queries=int(costs[name][use].sum()),
                            **d.counts(truth[use], base[use], verdict[use]))
        row['side_length'] = [[d.counts(truth[:, s, j], base[:, s, j], verdict[:, s, j])
                               for j in range(3)] for s in range(2)]
        if name != 'V3':
            h = verdicts[name.split('_')[0]+'_H']
            row['h_gain'] = int((missed & (h == 'REJECT') & (verdict == 'PASS')).sum())
            row['h_loss'] = int((missed & (h == 'PASS') & (verdict == 'REJECT')).sum())
        policies[name] = row
    unseen = unseen_summary(data['unseen'], a['all_base'][~a['seen']])
    v3, blind = policies['V3']['all']['table'], unseen['table']
    require([v3[k] for k in ('PENETRATION_PASS', 'PENETRATION_REJECT', 'FREE_PASS',
                              'CONTACT_PASS')] == [32, 160, 300, 48]
            and [blind[k] for k in ('PENETRATION_PASS', 'PENETRATION_REJECT', 'FREE_PASS',
                                     'FREE_REJECT', 'CONTACT_PASS')] == [20, 172, 257, 43, 48]
            and unseen['conflicting_units'] == 48 and unseen['min_binary_errors'] == 48
            and policies['batch_sparse']['all']['fixed'] == 32
            and policies['batch_wide']['all']['fixed'] == 28, 'C4 reference replay')
    return dict(policies=policies, readouts=readouts, unseen=unseen, audit_tiles=90*18,
                distinct_misses=int(missed.reshape(18, 5, 2, 3).any(1).sum()),
                layouts_with_miss=int(missed.reshape(18, -1).any(1).sum()),
                available_hit=int(((counts > 0).any(2) & danger).sum()),
                available_harm=int(((counts > 0).any(2) & ~danger).sum()))


def main(out, root, source, pin, bank):
    hashes = {}

    def freeze(name, arrays):
        path = out/(name+'.npz')
        hashes[name] = d.seal(path, arrays)
        return _npz(path, hashes[name], arrays)

    params = freeze('weights', refit(source, pin, bank))
    panel, hy, phys = (Archive(root, key) for key in ('s67c4scene1', 's67c4gpu1', 's67c4phys1'))
    train_prefixes = {r['prefix'] for r in json.loads(d.Archive(root, 'panel').read('index.json'))}
    a = freeze('observed', histories(panel, hy, phys, train_prefixes))
    pred = freeze('requests', nominate(a, params))
    counts = freeze('replies', {'counts': measurements(panel, a)})['counts']
    verdicts, costs = decisions(a, pred, counts)
    verdicts = freeze('decisions', verdicts)
    data = labels(panel, a)
    summary = summarize(a, pred, counts, verdicts, costs, data)
    freeze('private', dict(**data, **verdicts, **{'cost_'+k: v for k, v in costs.items()}))
    dump(out/'done.json', dict(c17a=pin, bank=intent.BANK, registry=digest(REGISTRY),
                               c4=[z.pin for z in (panel, hy, phys)], c5=d.RUNS['panel'],
                               script=digest(__file__), intent=digest(intent.__file__),
                               feedback=digest(fb.__file__), evaluate=digest(evaluate.__file__),
                               **hashes, summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    destination, outputs, parent, receipt_pin, bounds = sys.argv[1:]
    main(Path(destination), Path(outputs), Path(parent), receipt_pin, Path(bounds))

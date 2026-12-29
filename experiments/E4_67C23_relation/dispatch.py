"""C23-G. Dispatch a subset of a prepaid second plan before opening its measurements."""
import io
from pathlib import Path
import resource
import sys
from time import perf_counter
import zipfile
import zlib

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit

from experiments.E4_67C11_value.intake import dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _checked
from experiments.E4_67C22_segment import renew, retain, segment as seg
from wms.safemove import require
from . import opportunity as b, ordinal, shift

B = '9d69358269610876ffb8755fb0e2b7364378cb2827984bce4fa065beb5090905'
K = 32
PREDICTORS = ('visible', *retain.LEARN)
ARMS = ('first', 'spread', 'equal', *(tag+'_'+direction for tag in PREDICTORS
                                      for direction in ('hard', 'easy')))


def bitmap(left, mask):
    raw = np.packbits(left[mask])
    blob = zlib.compress(raw.tobytes(), 9)
    restored = np.frombuffer(zlib.decompress(blob), dtype='u1')
    require(np.array_equal(restored, raw) and
            np.array_equal(np.unpackbits(restored, count=int(mask.sum())), left[mask]),
            'bitmap reconstruction')
    return raw.size, len(blob)


def write(start, plan, replies, old):
    size = len(old['index'])
    data = dict(index=old['index'], ordinal=np.empty((size, 64), '<u2'),
                context=np.empty((size, 32), 'u1'))
    for n, (f, r) in enumerate(old['index']):
        axis, cols, data['context'][n] = ordinal.inputs(start, plan, r, int(f))
        xyz = replies[retain.SCENES[f]+'_near_two__xyz'][r]
        dist = np.linalg.norm(xyz[:, :2]-seg.expiry.CAMERA, axis=1)
        data['ordinal'][n] = ordinal.encode(*retain.raster(axis), cols, dist-seg.clearance.GUARD)
    return data


def restore(start, plan, data, n):
    f, r = data['index'][n]
    axis, cols, context = ordinal.inputs(start, plan, r, int(f))
    return ordinal.restore('ordinal', data, n, axis, cols, context)


def admit(start, plan, replies, old, data):
    require(np.array_equal(data['index'], np.argwhere(old['first'] == 'UNKNOWN')), 'pending index')
    grant = np.zeros_like(old['first'], bool)
    sizes = np.empty((len(data['index']), 2), int)
    for n, (f, r) in enumerate(data['index']):
        i, side, j = plan['rows'][r]
        path, halt = shift.masks(plan, r)
        left = restore(start, plan, data, n)
        raw = seg.possible(tuple(start['axes'][i, side]), plan['columns'][r],
                           replies[retain.SCENES[f]+'_near_two__xyz'][r])
        require(np.array_equal(left, raw), 'ordinal cell mismatch')
        grant[f, r] = plan['old'][r] or not (left & halt).any()
        sizes[n] = bitmap(raw, halt | (path & seg.necessary(j, .75, .375)))
    return dict(grant=grant, bitmap=sizes[:, 0], compressed=sizes[:, 1])


def validate_predictions(cases, pred):
    ids = np.array([c.n for c in cases])
    family = np.array([c.family for c in cases])
    offsets = np.r_[0, np.cumsum([len(c.cells) for c in cases])]
    require(np.array_equal(ids, pred['index']) and np.array_equal(family, pred['family'])
            and np.array_equal(offsets, pred['offsets'])
            and np.array_equal(np.concatenate([c.cells for c in cases]), pred['cells']),
            'prediction identity')
    for held in range(3):
        require(np.array_equal(pred[f'train_{held}'], ids[family != held]), 'training fold')
    for tag in PREDICTORS:
        p = pred[tag]
        require(p.shape == (offsets[-1],) and np.all((0 <= p) & (p <= 1)), 'invalid probability')
        for c, lo, hi in zip(cases, offsets[:-1], offsets[1:], strict=True):
            if tag == 'visible':
                expected = c.visible
            else:
                w = pred[f'{tag}_{c.family}']
                expected = expit(c.x[tag] @ w[1:]+w[0])
            require(np.allclose(p[lo:hi], expected, atol=1.e-10, rtol=0.), 'fold predictions')


def nearest(grid, cells, left, active, radius):
    """Map reachable targets to indices in the original ordered P, retaining only live sources."""
    src = np.flatnonzero(left[cells])
    dst = np.flatnonzero(active)
    if not len(dst):
        return np.empty(0, int)
    require(len(src), 'missing predecessor')
    x, y = grid[cells[src]], grid[dst]
    distance, index = cKDTree(x).query(y, k=2, workers=1)
    require(np.all(distance[:, 0] <= radius), 'unreachable successor')
    # In a distance tie use the smallest original grid index.
    for j in np.flatnonzero(distance[:, 0] == distance[:, 1]):
        index[j, 0] = np.sum((x-y[j])**2, axis=1).argmin()
    return src[index[:, 0]]


def incidence(axis, columns, active):
    raster, edges = retain.raster(axis)
    require(columns.shape == (64,) and len(np.unique(columns)) == 64
            and np.all((0 <= columns) & (columns < raster.width)), 'plan addresses')
    local = np.full(raster.count, -1)
    local[active] = np.arange(active.sum())
    bits = np.zeros((64, int(active.sum())), bool)
    bits[:, raster.origin[active]] = True
    for k, col in enumerate(columns):
        ids = local[raster.cell[edges[col]]]
        bits[k, ids[ids >= 0]] = True
    return bits


def greedy(bits, weight):
    """Rank by marginal union coverage, with original slot as the secondary key."""
    require(weight.shape == (bits.shape[1],) and np.all(np.isfinite(weight) & (weight > 0)),
            'coverage weights')
    available = np.ones(len(bits), bool)
    live = weight.copy()
    order = []
    for _ in range(len(bits)):
        score = bits @ live
        score[~available] = -1.
        k = score.argmax()
        order.append(k)
        available[k] = False
        live[bits[k]] = 0.
    return np.array(order)


def ranking(columns, bits, probability):
    order = dict(first=np.arange(64), spread=seg.cover.complete(seg.b.THETA[columns], np.empty(0, int), 64),
                 equal=greedy(bits, np.ones(bits.shape[1])))
    for tag in PREDICTORS:
        order[tag+'_hard'] = greedy(bits, 1.+probability[tag])
        order[tag+'_easy'] = greedy(bits, 2.-probability[tag])
    return order


def schedule(start, plan, data, grant, cases, pred):
    require(np.array_equal(np.argwhere(grant), np.array([(c.f, c.r) for c in cases]))
            and int(grant.sum()) == 214, 'second authorization')
    orders = {tag: np.empty((len(cases), 64), 'u1') for tag in ARMS}
    planned = dict(rows=np.array([(c.f, c.r, c.m, c.n) for c in cases]),
                   columns=np.stack([c.columns for c in cases]))
    active_rows, predecessors, patterns, sizes = [], [], [], []
    for k, c in enumerate(cases):
        require(tuple(data['index'][c.n]) == (c.f, c.r)
                and c.family == plan['rows'][c.r, 0]//36, 'case identity')
        left = restore(start, plan, data, c.n)
        path, _ = shift.masks(plan, c.r)
        cells = np.flatnonzero(path & seg.necessary(c.j, .75, .375))
        require(np.array_equal(c.cells, cells), 'predecessor identity')
        active = renew.carry(c.j, .75, .625, path & left, .375)
        source = nearest(renew.grid(), cells, left, active, .25*renew.V+2*seg.expiry.HALF+1.e-9)
        bits = incidence(c.axis, c.columns, active)
        p = {tag: pred[tag][pred['offsets'][k]+source] for tag in PREDICTORS}
        for tag, order in ranking(c.columns, bits, p).items():
            orders[tag][k] = order
        active_rows.append(np.packbits(active))
        predecessors.append(cells[source])
        sizes.append(len(source))
        patterns.append(ordinal.fingerprint(dict(axis=np.asarray(c.axis), length=np.array([c.j]),
                                                columns=c.columns, active=active_rows[-1])))
    require(all(np.all(np.sort(v, axis=1) == np.arange(64)) for v in orders.values()), 'ranking')
    planned.update(active=np.stack(active_rows), predecessor=np.concatenate(predecessors),
                   offsets=np.r_[0, np.cumsum(sizes)], pattern=np.array(patterns))
    return dict(**planned, **orders)


def selected_rows(member, slots):
    """Read only selected triples in forward file order, returning each in rank order."""
    require(np.lib.format.read_magic(member) == (1, 0), 'NPY version')
    shape, fortran, dtype = np.lib.format.read_array_header_1_0(member)
    require(not fortran and shape == (len(slots), 64, 3) and dtype == np.dtype('<f8')
            and slots.shape == (shape[0], K) and slots.dtype.kind in 'iu'
            and np.all((0 <= slots) & (slots < 64))
            and np.all(np.diff(np.sort(slots, axis=1), axis=1) > 0), 'second layout or slots')
    offset, width = member.tell(), 3*dtype.itemsize
    for row, keep in enumerate(slots):
        xyz = np.empty((K, 3), dtype)
        for k in np.argsort(keep):
            member.seek(offset+(64*row+int(keep[k]))*width)
            xyz[k] = np.frombuffer(member.read(width), dtype=dtype, count=3)
        require(np.isfinite(xyz).all(), 'second measurement')
        yield xyz


def replay(source, start, plan, first, schedule):
    blob = _checked(source/'decisions.npz', check(source, retain.PIN)['decisions'])
    result = {}
    ix = tuple(plan['rows'].T)
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        for tag in ARMS:
            states = np.repeat(start['initial'][None], len(retain.SCENES), axis=0)
            proof = np.empty((len(schedule['rows']), 3))
            for f, scene in enumerate(retain.SCENES):
                states[f][ix] = first[f]
                ids = np.flatnonzero(schedule['rows'][:, 0] == f)
                require(np.array_equal(schedule['rows'][ids, 2], np.arange(len(ids))), 'second index')
                slots = schedule[tag][ids, :K]
                with archive.open(scene+'_near_renew__xyz.npy') as member:
                    for k, chosen, xyz in zip(ids, slots, selected_rows(member, slots), strict=True):
                        r = schedule['rows'][k, 1]
                        i, side, j = plan['rows'][r]
                        cols = schedule['columns'][k, chosen]
                        require(states[f, i, side, j] == 'UNKNOWN', 'not eligible')
                        states[f, i, side, j], proof[k] = seg.verify(
                            tuple(start['axes'][i, side]), j, .75, .625, cols, xyz, schedule['active'][k])
            result[tag] = states
            result[tag+'_proof'] = proof
    return result


def subset(state, full):
    require(state.shape == full.shape and np.isin(state, seg.d.OUTCOMES).all()
            and np.all((state == full) | (state == 'UNKNOWN')), 'unsupported verdict')


def compare(source, start, plan, grant, states):
    base = retain.read(source, 'decisions', [s+'_near_renew__'+key for s in retain.SCENES
                                            for key in ('state', 'clock')])
    ix = tuple(plan['rows'].T)
    full = np.stack([base[s+'_near_renew__state'] for s in retain.SCENES])
    for f, scene in enumerate(retain.SCENES):
        require(np.array_equal(base[scene+'_near_renew__clock'], np.where(grant[f], .75, .5)),
                'D3 clocks')
        used = np.zeros_like(start['initial'], bool)
        used[ix] = grant[f]
        for tag in ARMS:
            state = states[tag][f]
            subset(state, full[f])
            require(np.array_equal(state[~used], full[f][~used]), 'non-dispatched decision')
    return full


def pairs(schedule, states, rows):
    f, r = schedule['rows'][:, :2].T
    i, s, j = rows[r].T
    loc = (f, i, s, j)
    result = dict(family=i//36)
    for tag in ARMS:
        result[tag] = states[tag][loc]
        chosen = np.sort(schedule[tag][:, :K], axis=1)
        result[tag+'_set'] = chosen
    paired = {}
    for tag in ARMS:
        current = result[tag]
        paired[tag] = {}
        for other in ARMS:
            if tag == other:
                continue
            changed = np.any(result[tag+'_set'] != result[other+'_set'], axis=1)
            prior = result[other]
            gain = (current == 'PASS') & (prior != 'PASS')
            loss = (current != 'PASS') & (prior == 'PASS')
            require(np.all((prior == current) | changed), 'identical response changed verdict')
            paired[tag][other] = dict(changed=int(changed.sum()), gain=int(gain.sum()),
                                      loss=int(loss.sum()),
                                      gain_patterns=len(set(schedule['pattern'][gain])),
                                      loss_patterns=len(set(schedule['pattern'][loss])),
                                      reject_gain=int(((current == 'REJECT') & (prior != current)).sum()),
                                      reject_loss=int(((prior == 'REJECT') & (prior != current)).sum()),
                                      gain_by_scene=np.bincount(f[gain], minlength=3).tolist(),
                                      loss_by_scene=np.bincount(f[loss], minlength=3).tolist(),
                                      gain_by_family=np.bincount(i[gain]//36, minlength=3).tolist(),
                                      loss_by_family=np.bincount(i[loss]//36, minlength=3).tolist())
    return result, paired


def score(start, plan, first, grant, states, full, truth, schedule):
    ix = tuple(plan['rows'].T)
    gap = truth['gap']
    require(gap.shape == seg.RESULT and all(np.isfinite(truth[k]).all()
            for k in ('gap', 'stopped', 'last')), 'invalid reference')
    y = np.where(gap < -seg.EPS, 'PENETRATION', np.where(gap > seg.EPS, 'FREE', 'CONTACT'))
    policies = {tag: {} for tag in ARMS}
    scores = dict(truth=y, full=full)
    for f, scene in enumerate(retain.SCENES):
        use = grant[f]
        q = np.where(use, .75, .5)
        end = np.full(start['initial'].shape, -1.)
        end[ix] = q
        stop_idx = np.where(end < 0, 0, np.searchsorted(seg.TICKS, end)+1)
        backup = np.take_along_axis(truth['stopped'][f], stop_idx[..., None], -1)[..., 0]
        first_stop = truth['stopped'][f, ..., np.searchsorted(seg.TICKS, .5)+1][ix]
        paid = np.full(end.shape, 416)
        paid[ix] += 64+K*use
        bytes_used = np.zeros(end.shape, int)
        bytes_used[ix] = (first[f] == 'UNKNOWN')*128
        scores[scene+'_read'] = paid
        scores[scene+'_payload'] = bytes_used
        scores[scene+'_backup'] = backup
        second = schedule['rows'][:, 0] == f
        r = schedule['rows'][second, 1]
        require(np.array_equal(r, np.flatnonzero(use)), 'dispatch billing')
        for tag in ARMS:
            state = states[tag][f]
            passed = state == 'PASS'
            actual = np.where(passed, gap[f], backup)
            scores[scene+'_'+tag+'_actual'] = actual
            extra = passed[ix][r] & ~plan['old'][r]
            ratio = np.where(passed, 1., np.where(end >= 0., end+.125, 0.))
            report = seg.clearance.metrics(y[f], start['initial'], state)
            report.update(n=int(y[f].size), first=len(q), second=int(use.sum()),
                          unresolved_first=int((first[f] == 'UNKNOWN').sum()),
                          columns=int(paid.sum()), saved_columns=int(use.sum())*(64-K),
                          payload=int(bytes_used.sum()), old_pass=int((passed[ix][r] & plan['old'][r]).sum()),
                          extra_pass=int(extra.sum()),
                          extra_patterns=len(set(schedule['pattern'][second][extra])),
                          lost_pass=int(((full[f] == 'PASS') & ~passed).sum()),
                          lost_reject=int(((full[f] == 'REJECT') & (state != 'REJECT')).sum()),
                          missing_cells=int(states[tag+'_proof'][second, 0].sum()),
                          metres=float((ratio*seg.d.LENGTHS).sum()), actual_min_gap=float(actual.min()),
                          execution_penetrations=int((actual < -seg.EPS).sum()),
                          late=int((q > truth['last'][f][ix]+1.e-10).sum()),
                          unsafe_backup=int((first_stop < -seg.EPS).sum()
                                            + (backup[ix][use] < -seg.EPS).sum()))
            policies[tag][scene] = report
    return scores, policies


def distribution(sizes):
    return dict(n=len(sizes), minimum=int(sizes.min()), median=float(np.median(sizes)),
                maximum=int(sizes.max()), total=int(sizes.sum()),
                fits128=int((sizes <= 128).sum()), fits144=int((sizes <= 144).sum()),
                histogram={str(k): int(v) for k, v in zip(*np.unique(sizes, return_counts=True))})


def main(out, source, scored, archive, opportunity):
    began = perf_counter()
    seals = dict(parent=retain.PIN, prior=b.E3, historical=seg.value.SCORED, predictions=B)

    def seal(name, arrays):
        seals[name] = seg.d.seal(out/(name+'.npz'), arrays)

    def reload(name):
        with np.load(io.BytesIO(_checked(out/(name+'.npz'), seals[name])), allow_pickle=False) as z:
            return dict(z)

    receipt = check(opportunity, B)
    require(all(receipt[k] == seals[k] for k in ('parent', 'prior', 'historical')), 'B parents')
    start, plan, replies, old, cases = b.prepare(source, scored, archive)
    plan['old'] = start['grant'][tuple(plan['rows'].T)][:, -1]
    seal('payload', write(start, plan, replies, old))
    data = reload('payload')
    grants = admit(start, plan, replies, old, data)
    seal('grants', grants)
    del replies
    pred = seg.replay.load(opportunity, B, 'predictions')
    validate_predictions(cases, pred)
    prediction_bytes = {tag: pred[tag].nbytes for tag in PREDICTORS}
    model_bytes = {tag: [pred[f'{tag}_{f}'].nbytes for f in range(3)] for tag in retain.LEARN}
    seal('ranking', schedule(start, plan, data, grants['grant'], cases, pred))
    sealed = reload('ranking')
    first = old['first']
    del cases, old, pred, data
    states = replay(source, start, plan, first, sealed)
    seal('decisions', states)
    full = compare(source, start, plan, grants['grant'], states)
    matched, paired = pairs(sealed, states, plan['rows'])
    seal('paired', matched)
    truth = retain.read(source, 'scores', ('gap', 'last', 'stopped'))
    scores, policies = score(start, plan, first, grants['grant'], states, full, truth, sealed)
    seal('scores', scores)
    costs = dict(payload=128, context=32, slots=K, columns=plan['columns'][0].nbytes,
                 prediction_bytes=prediction_bytes, model_bytes=model_bytes,
                 scenes=list(retain.SCENES), ranking_slots=sealed['first'][0].nbytes,
                 second_plan=sealed['columns'][0].nbytes,
                 masks=plan['path'][0].nbytes+plan['halt'][0].nbytes,
                 zlib=zlib.ZLIB_RUNTIME_VERSION, bitmap=distribution(grants['bitmap']),
                 compressed=distribution(grants['compressed']),
                 elapsed_s=perf_counter()-began, process_peak_rss_kib=resource.getrusage(
                     resource.RUSAGE_SELF).ru_maxrss)
    seals['summary'] = dump(out/'summary.json', dict(resources=costs, policies=policies, paired=paired))
    for arm in policies.values():
        for row in arm.values():
            require(not any(row[k] for k in ('late', 'unsafe', 'normal_reject', 'unsafe_backup',
                                             'execution_penetrations')), 'physical error, see summary')
    dump(out/'done.json', seals)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

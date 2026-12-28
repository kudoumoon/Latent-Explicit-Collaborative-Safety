"""C23-E. Exact negative-evidence replay for one frozen grid and first scan."""
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np

from experiments.E4_67C11_value.intake import digest, dump, fingerprint
from experiments.E4_67C22_segment import renew, retain, segment as seg
from wms.safemove import require
from wms.spatial import Body, EPS
from . import shift

SOURCE = '2b93191191c1406c779eabdb1070c2b154c0c668af630ebea3807502383f89e3'
BYTES = dict(e3=144, full=512, ordinal=128)
CAP = 144


def sorted_edges(raster, per_column, cols):
    require(cols.ndim == 1 and cols.dtype.kind in 'iu' and len(cols)
            and len(np.unique(cols)) == len(cols)
            and np.all((cols >= 0) & (cols < raster.width)), 'invalid first plan')
    for col in cols:
        edges = per_column[col]
        require(len(edges) <= np.iinfo(np.uint16).max, 'prefix capacity')
        yield edges[np.argsort(raster.need[edges], kind='stable')]


def encode(raster, per_column, cols, certified):
    """Input is horizontal range minus GUARD, strictly positive on every purchased ray."""
    require(certified.shape == cols.shape and certified.dtype == np.float64
            and np.isfinite(certified).all() and np.all(certified > 0.), 'invalid ranges')
    return np.array([np.searchsorted(raster.need[edge], limit, side='left')
                     for edge, limit in zip(sorted_edges(raster, per_column, cols),
                                            certified, strict=True)], dtype='<u2')


def decode(raster, per_column, cols, counts, stored, expected):
    require(np.array_equal(stored, expected), 'stale context')
    require(counts.shape == cols.shape and counts.dtype == np.dtype('<u2'), 'invalid payload')
    left = ~raster.origin
    for edge, n in zip(sorted_edges(raster, per_column, cols), counts, strict=True):
        n = int(n)
        require(n <= len(edge) and (not n or n == len(edge) or
                raster.need[edge[n-1]] < raster.need[edge[n]]), 'invalid cut')
        left[raster.cell[edge[:n]]] = False
    return left


def context(axis, row, cols, clock, namespace):
    """Recomputed at read time. All arms carry the same context guard."""
    raster, _ = retain.raster(axis)
    params = [seg.clearance.GUARD, seg.clearance.RADIUS, seg.expiry.HALF, renew.V,
              seg.expiry.FREE, seg.timed.R, EPS, Body.radius, Body.half, .25, *seg.d.LENGTHS]
    key = fingerprint(dict(axis=np.asarray(axis), row=row, columns=cols, clock=np.asarray(clock),
                           namespace=np.array(namespace), grid=renew.grid(), params=np.array(params),
                           theta=seg.b.THETA, camera=seg.expiry.CAMERA, need=raster.need,
                           cell=raster.cell, pixel=raster.pixel, origin=raster.origin))
    return np.frombuffer(bytes.fromhex(key), 'u1')


def raw_possible(raster, cols, distances):
    require(distances.dtype == np.float64 and distances.shape == cols.shape
            and np.all(distances > seg.clearance.GUARD), 'invalid raw measurements')
    lengths = np.zeros(raster.width)
    lengths[cols] = distances-seg.clearance.GUARD
    return raster.possible(lengths)


def inputs(start, plan, r, namespace):
    i, s, _ = plan['rows'][r]
    axis = tuple(start['axes'][i, s])
    cols = plan['columns'][r]
    clock = (plan['t'][r], plan['q'][r], renew.DUE-renew.LAG, renew.DUE)
    require(clock == (.375, .5, .625, .75), 'clock change')
    return axis, cols, context(axis, plan['rows'][r], cols, clock, namespace)


def write(start, plan, reply, selection, namespace):
    """Consume raw first responses once, before any second measurements are opened."""
    index = np.flatnonzero(reply['state'] == 'UNKNOWN')
    n = len(index)
    data = dict(index=index, context=np.empty((n, 32), 'u1'),
                e3_slots=np.empty((n, 16), 'u1'), e3=np.empty((n, 16), '<f8'),
                full=np.empty((n, 64), '<f8'), ordinal=np.empty((n, 64), '<u2'))
    for r, (i, s, j) in enumerate(plan['rows']):
        axis = tuple(start['axes'][i, s])
        cols, xyz = plan['columns'][r], reply['xyz'][r]
        state, _ = seg.verify(axis, j, .5, .375, cols, xyz, plan['path'][r])
        require(state == reply['state'][r], 'first response disagreement')
    for k, r in enumerate(index):
        axis, cols, data['context'][k] = inputs(start, plan, r, namespace)
        xyz = reply['xyz'][r]
        slots = selection[r]
        require(slots.shape == (16,) and slots.dtype.kind in 'iu' and len(np.unique(slots)) == 16
                and np.all((slots >= 0) & (slots < 64)), 'invalid E3 choice')
        dist = np.linalg.norm(xyz[:, :2]-seg.expiry.CAMERA, axis=1)
        ras, edges = retain.raster(axis)
        require(np.array_equal(raw_possible(ras, cols, dist), seg.possible(axis, cols, xyz))
                and np.array_equal(raw_possible(ras, cols[slots], dist[slots]),
                                   seg.possible(axis, cols[slots], xyz[slots])), 'range conversion')
        data['e3_slots'][k], data['e3'][k], data['full'][k] = slots, dist[slots], dist
        data['ordinal'][k] = encode(ras, edges, cols, dist-seg.clearance.GUARD)
    for arm, size in BYTES.items():
        charge = data[arm].nbytes + (data['e3_slots'].nbytes if arm == 'e3' else 0)
        require(charge == n*size, 'payload accounting')
    return data


def restore(arm, data, k, axis, cols, expected):
    """The ordinal reader needs neither first ranges nor a previous classification."""
    ras, edges = retain.raster(axis)
    stored = data['context'][k]
    if arm == 'ordinal':
        return decode(ras, edges, cols, data[arm][k], stored, expected)
    require(np.array_equal(stored, expected), 'stale raw context')
    if arm == 'e3':
        cols = cols[data['e3_slots'][k]]
    return raw_possible(ras, cols, data[arm][k])


def admit(start, plan, data, namespace):
    n = len(plan['rows'])
    log = {tag: np.zeros(n, bool) for tag in BYTES}
    log.update(mismatch=np.zeros(n, int), relevant_bitmap=np.zeros(n, int),
               complete_bitmap=np.zeros(n, int), max_edges=np.zeros(n, int))
    for k, r in enumerate(data['index']):
        axis, cols, expected = inputs(start, plan, r, namespace)
        path, halt = shift.masks(plan, r)
        j = plan['rows'][r, 2]
        cells = path & seg.necessary(j, .75, .375)
        if not plan['old'][r]:
            cells |= halt
        left = {tag: restore(tag, arm_data(data, tag), k, axis, cols, expected) for tag in BYTES}
        log['mismatch'][r] = np.count_nonzero(left['ordinal'] != left['full'])
        log['max_edges'][r] = max(len(retain.raster(axis)[1][col]) for col in cols)
        log['complete_bitmap'][r] = np.packbits(left['full']).nbytes
        bitmap = np.packbits(left['full'][cells])
        log['relevant_bitmap'][r] = bitmap.nbytes
        restored = np.ones_like(cells)
        restored[cells] = np.unpackbits(bitmap, count=int(cells.sum()))
        require(np.array_equal(restored & cells, left['full'] & cells), 'bitmap roundtrip')
        for tag in BYTES:
            log[tag][r] = plan['old'][r] or not (halt & left[tag]).any()
    return log


def replay(arm, start, plan, first, data, grants, columns, second, namespace):
    state = start['initial'].copy()
    state[tuple(plan['rows'].T)] = first
    for k, r in enumerate(data['index']):
        if not grants[r]:
            continue
        axis, cols, expected = inputs(start, plan, r, namespace)
        i, s, j = plan['rows'][r]
        path, _ = shift.masks(plan, r)
        left = restore(arm, data, k, axis, cols, expected)
        active = renew.carry(j, .75, .625, path & left, .375)
        state[i, s, j], _ = seg.verify(axis, j, .75, .625, columns[r], second[r],
                                        np.packbits(active))
    return state


def score(start, plan, first, grants, states, gap, patterns):
    initial = start['initial']
    idx = tuple(plan['rows'].T)
    pending = first == 'UNKNOWN'
    y = np.where(gap[..., 0] < -EPS, 'PENETRATION',
                 np.where(gap[..., 0] > EPS, 'FREE', 'CONTACT'))
    bitmap = grants['relevant_bitmap'][pending]
    summary = dict(n=y.size, first=len(first), pending=int(pending.sum()),
                   possible_cells=int(len(renew.grid())*pending.sum()),
                   cell_errors=int(grants['mismatch'].sum()),
                   max_edges=int(grants['max_edges'].max()),
                   full_bitmap_bytes=int(grants['complete_bitmap'].max()),
                   relevant_bitmap_bytes=bitmap.tolist(),
                   bitmap_fits=int((bitmap <= CAP).sum()), policies={})
    scores = dict(truth=y)
    for arm, size in BYTES.items():
        use = grants[arm]
        state = states[arm]
        brake = np.ones(y.shape, int)
        brake[idx] = np.where(use, 3, 2)
        actual = np.where(state == 'PASS', gap[..., 0],
                          np.take_along_axis(gap, brake[..., None], -1)[..., 0])
        charge = np.zeros(y.shape, int)
        charge[idx] = pending*size
        read = np.full(y.shape, 416)
        read[idx] += 64+64*use
        scores[arm+'_actual'] = actual
        scores[arm+'_bytes'] = charge
        scores[arm+'_read'] = read
        passed = state[idx] == 'PASS'
        extra = passed & use & ~plan['old']
        row = seg.clearance.metrics(y, initial, state)
        row.update(payload_bytes=size, total_payload_bytes=int(charge.sum()), within_cap=size <= CAP,
                   read=int(read.sum()), second=int(use.sum()), extra_pass=int(extra.sum()),
                   extra_pass_patterns=len(set(patterns[extra])),
                   grant_changes_vs_full=int((use != grants['full']).sum()),
                   decision_changes_vs_full=int((state != states['full']).sum()),
                   execution_penetrations=int((actual < -EPS).sum()), min_gap=float(actual.min()),
                   unsafe_backup=int((gap[..., 2][idx] < -EPS).sum()+
                                     (gap[..., 3][idx][use] < -EPS).sum()))
        summary['policies'][arm] = row
    return scores, summary


def arm_data(data, arm):
    fields = ['index', 'context', arm]
    if arm == 'e3':
        fields.append('e3_slots')
    return {key: data[key] for key in fields}


def main(out, source):
    began = perf_counter()
    seals = dict(parent=SOURCE)

    def seal(key, arrays):
        seals[key] = seg.d.seal(out/(key+'.npz'), arrays)

    def read(key, fields=None):
        return seg.replay.load(source, SOURCE, key, fields)

    start = read('start', ('initial', 'axes', 'grant'))
    plan = read('requests')
    idx = tuple(plan['rows'].T)
    require(start['initial'].shape == (24, 2, 3)
            and np.array_equal(plan['rows'], shift.eligible(start['initial'], start['grant'][..., 2]))
            and np.array_equal(plan['old'], start['grant'][idx][:, -1])
            and np.all(plan['q'] == .5) and np.all(plan['t'] == .375)
            and plan['columns'].shape == (len(plan['rows']), 64), 'fixed C23-C clock and actions')
    pending = {}
    for ns, name in enumerate(shift.SPEEDS):
        reply = read(name+'_first', ('state', 'xyz'))
        keep = read(name+'_selection', ('e3',))['e3']
        key = name+'_payload'
        seal(key, write(start, plan, reply, keep, ns))
        first = reply['state']
        del reply
        path = out/(key+'.npz')
        require(digest(path) == seals[key], 'payload receipt')
        with np.load(path, allow_pickle=False) as f:
            data = dict(f)
        grants = admit(start, plan, data, ns)
        seal(name+'_grants', grants)
        old = read(name+'_selection', ('full_grant', 'e3_grant', 'columns'))
        require(not grants['mismatch'].any() and np.array_equal(grants['ordinal'], grants['full'])
                and all(np.array_equal(grants[tag], old[tag+'_grant']) for tag in ('e3', 'full')),
                'cell or grant disagreement')
        second = read(name+'_decisions', ('second',))['second']
        states = {tag: replay(tag, start, plan, first, arm_data(data, tag), grants[tag],
                              old['columns'], second, ns) for tag in BYTES}
        seal(name+'_decisions', states)
        previous = read(name+'_decisions', ('full', 'e3', 'pattern'))
        require(all(np.array_equal(states[tag], previous[tag]) for tag in ('full', 'e3'))
                and np.array_equal(states['ordinal'], states['full']), 'decision disagreement')
        pending[name] = first, grants, states, previous['pattern']
    branches = {}
    for name, (first, grants, states, patterns) in pending.items():
        gap = read(name+'_scores', ('gap',))['gap']
        scores, branches[name] = score(start, plan, first, grants, states, gap, patterns)
        seal(name+'_scores', scores)
    resources = dict(context_per_record=32, sample_plan_bytes=plan['columns'][0].nbytes,
                     mask_bytes=plan['path'][0].nbytes+plan['halt'][0].nbytes,
                     request_arrays_bytes=sum(v.nbytes for v in plan.values()),
                     start_arrays_bytes=sum(v.nbytes for v in start.values()),
                     grid_bytes=renew.grid().nbytes, raster_bytes=[], column_index_bytes=[])
    for axis in np.unique(start['axes'].reshape(-1, 2), axis=0):
        ras, per_col = retain.raster(tuple(axis))
        resources['raster_bytes'].append(sum(x.nbytes for x in (ras.pixel, ras.cell, ras.need, ras.origin)))
        resources['column_index_bytes'].append(sum(x.nbytes for x in per_col))
    resources.update(elapsed_s=perf_counter()-began, process_peak_rss_kib=resource.getrusage(
        resource.RUSAGE_SELF).ru_maxrss)
    seals['summary'] = dump(out/'summary.json', dict(cap=CAP, branches=branches, resources=resources))
    for branch in branches.values():
        for row in branch['policies'].values():
            require(not any(row[k] for k in ('unsafe', 'normal_reject', 'execution_penetrations',
                                             'unsafe_backup')), 'physical error, see summary')
    dump(out/'done.json', seals)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

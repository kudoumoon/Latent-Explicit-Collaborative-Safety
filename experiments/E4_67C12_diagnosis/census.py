"""C12-C. Join sealed evaluations to coverage and source histories. No new decisions."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.audit_score import arm, decision, split, verified
from experiments.E4_67C11_value.coverage_score import decompose
from experiments.E4_67C11_value.intake import dump, digest
from experiments.E4_67C11_value.panels import check, A0, A1, AUDIT
from experiments.E4_67C11_value.replay import receipt
from .life import BOUNDS

COVER = 'da0538b3ba93556b34d443c5b46b079be48698403ae920cabd5e349d7ae9abb2'
WINDOWS = ('recent', 'sampled', 'union')
METHODS = ('last', 'actual', *WINDOWS)


def shared(start_limit, extra_limits, totals):
    """Integer bounds on covered cells. Each row has the same start count."""
    lo, hi = 0, start_limit
    for limit, total in zip(extra_limits, totals, strict=True):
        lo, hi = max(lo, total-limit), min(hi, total)
    require(0 <= lo <= hi, 'inconsistent shared start')
    return [lo, hi], [[n-hi, n-lo] for n in totals]


def region(b):
    counts = [b[k]['clear'] for k in WINDOWS]
    require(0 <= counts[0] <= counts[1] <= counts[2] <= b['union']['valid']
            <= b['union']['seen'] <= b['cells'], 'opportunity order')
    return dict(cells=b['cells'], unseen=b['cells']-b['union']['seen'],
                **{k: [n, n] for k, n in zip(WINDOWS, counts)})


def align(r, g, b, audits, covers):
    """A1 and A2 share the same support in the sealed cohort. Keep NA rows."""
    request = dict(trial=r['trial'], scene=r['scene'], protocol=arm(r), start=None)
    start = b['bounds_log']['start']
    rows = []
    pairs = zip(g['v3'], g['last'], b['bounds'], audits, covers, strict=True)
    for j, (v, last, bound, a, c) in enumerate(pairs):
        protocol = arm(r)
        if r['actions'] == 34 and j == 1:
            protocol += '_stop'
        if protocol == 'counterfactual' and a['protocol'] == 'counterfactual_static':
            protocol += '_static'
        require(r['trial'] == a['trial'] == c['trial'] and j == a['idx'] == c['idx']
                and r['scene'] == a['scene'] == c['scene'] and r['group'] == a['group']
                and protocol == a['protocol'] == c['protocol'] and a['y'] == c['y']
                and a['last'] == decision(last) and a['v3'] == decision(v)
                and all(a[k] == v[k] for k in ('missing', 'required', 'physical', 'reason')),
                'A0/A1/A2 alignment')
        require(v['unsupported'] == last['unsupported'] == bound['unsupported']
                and c['applicable'] == bool(start) == (not v['unsupported']), 'support')
        row = {k: a[k] for k in ('trial', 'scene', 'idx', 'protocol', 'y', 'last', 'v3',
                                  'physical', 'required', 'missing', 'reason')}
        row.update(extra=None, last_missing=last['missing'])
        rows.append(row)
        if start:
            e = bound['extra']
            require(last['required'] == v['required'] == bound['required']
                    and 0 <= v['missing'] == c['missing'] <= last['missing'] <= v['required']
                    and last['missing'] > 0 and decompose(start, e, v) == c['loss']
                    and c['no_extra'] == (e['cells'] == 0)
                    and all(c[k+'_unseen'] == (x['union']['seen'] < x['cells'])
                            and c[k+'_gap'] == (x['union']['clear'] < x['cells'])
                            for k, x in [('start', start), ('extra', e)])
                    and (not protocol.endswith('_stop') or e['cells'] == 0), 'A2 partition')
            row.update(extra=region(e), loss=c['loss'])
    if start:
        s = request['start'] = region(start)
        require(s['cells'] > 0 and b['bounds_log']['terminal_blind']['z_m'] < .05, 'start')
        limits = [x['extra']['recent'][0] for x in rows]
        for method, key in [('actual', 'missing'), ('last', 'last_missing')]:
            totals = [x['required']-x[key] for x in rows]
            s[method], intervals = shared(s['recent'][0], limits, totals)
            for x, interval in zip(rows, intervals):
                x['extra'][method] = interval
        request['anchor'] = ('stop' if any(x['protocol'].endswith('_stop') for x in rows)
                             else 'empty' if any(not x['extra']['cells'] for x in rows)
                             else 'shared')
    return request, rows


def scene_rates(rows, key, method):
    """Equal scene weight. Leave out one whole scene at a time."""
    rates = []
    for group in split(rows, 'scene').values():
        rates.append([sum(x[key][method][j] == x[key]['cells'] for x in group)/len(group)
                      for j in (0, 1)])
    if not rates:
        return None
    a = np.array(rates)
    leave = np.stack([np.delete(a, j, axis=0).mean(0) for j in range(len(a))]) if len(a) > 1 else None
    return dict(mean=a.mean(0).tolist(), leave=None if leave is None else
                [leave.min(0).tolist(), leave.max(0).tolist()])


def decisions(rows):
    return Counter(x['v3'] for x in rows)


def coverage(rows, key):
    valid = [x for x in rows if x[key] is not None]
    empty = [x for x in valid if not x[key]['cells']]
    subset = [x for x in valid if x[key]['cells']]
    out = dict(n=len(rows), applicable=len(valid), nonempty=len(subset),
               scenes=len({x['scene'] for x in subset}), cells=sum(x[key]['cells'] for x in subset),
               unseen_gap=sum(x[key]['unseen'] > 0 for x in subset))
    if key == 'extra':
        out.update(v3=decisions(rows), last=Counter(x['last'] for x in rows),
                   no_extra=decisions(empty), nonempty_v3=decisions(subset),
                   unsupported=Counter(x['reason'] for x in rows if x[key] is None))
    else:
        out['anchor'] = Counter(x['anchor'] for x in subset)
    for method in METHODS:
        full = [[x for x in subset if x[key][method][j] == x[key]['cells']] for j in (0, 1)]
        out[method] = dict(covered=[sum(x[key][method][j] for x in subset) for j in (0, 1)],
                           ambiguous=sum(x[key][method][0] != x[key][method][1] for x in subset),
                           full=list(map(len, full)), scene_full_rate=scene_rates(subset, key, method),
                           full_rate=[len(q)/len(subset) for q in full] if subset else None)
        if key == 'extra':
            out[method].update(full_v3=list(map(decisions, full)),
                               full_v3_scenes=[{d: len({x['scene'] for x in sub})
                                                for d, sub in split(q, 'v3').items()} for q in full],
                               full_scenes=[len({x['scene'] for x in q}) for q in full])
    return out


def source_counts(history, final):
    """Old source transitions, counting multiple exit flags as one bit mask."""
    surface = free = 0
    total = Counter()
    for h in history:
        require(h['s_old'] == surface == sum(h[f's_{i}'] for i in range(10))
                and h['f_old'] == free == sum(h[f'f_{i}'] for i in range(18))
                and not any(h[f's_{i}'] for i in range(10, 18))
                and not any(h[f'f_{i}'] for i in [8, 9, *range(12, 18)])
                and h['f_refresh'] == h['f_10']+h['f_11']
                and h['f_refresh_expired'] == h['f_11'] and h['s_9'] <= h['s_cap_total']
                and all(n >= 0 for n in h.values()), 'old source balance')
        for k in ('s', 'f'):
            require(h[k+'_nearer_retained']+h[k+'_not_seen_retained'] <= h[k+'_0'],
                    'retained source subsets')
        surface = h['s_0']+h['s_new_kept']
        free = h['f_0']+h['f_refresh']+h['f_added']
        total.update(h)
    require((surface, free) == (final['surface'], final['free']), 'A1 terminal counts')
    return total


def terminal(trace, code):
    """Recheck the last actual disappearance, including rewrites after earlier loss."""
    n = len(code)
    last = np.full(n, -1)
    status = np.full(n, 8)
    for t, (clear, domain, deny, fresh, present) in enumerate(trace):
        require(np.array_equal(fresh, clear & domain) and not (clear & deny).any(), 'write')
        lost = (status == 0) & ~fresh
        status[lost] = ((t-last[lost] > 24).astype(int) + 2*(~domain[lost]) + 4*deny[lost])
        status[fresh], last[fresh] = 0, t
        require(np.array_equal(status == 0, present), 'cell recurrence')
    require(np.array_equal(status, code), 'last loss')
    clear = trace[:, 0]
    recent, sampled = clear[-25:].any(0), clear.any(0)
    require(not ((code == 0) & ~recent).any(), 'stale active cell')
    return dict(last=trace[-1, 3], actual=code == 0, recent=recent, sampled=sampled)


def counts(mask, code, windows, expected=None):
    """Disjoint A2 strata by terminal code. The unsampled stratum has no V3 write."""
    if expected is not None:
        require(mask.sum() == expected['cells'] and all(
            expected[k] == [int((mask & w).sum())]*2 for k, w in windows.items()),
            'A1/A2 vs life by region')
    recent, sampled = windows['recent'], windows['sampled']
    parts = dict(age=sampled & ~recent, management=recent & (code != 0))
    result = {k: np.bincount(code[mask & m], minlength=9).tolist() for k, m in parts.items()}
    result['all'] = np.bincount(code[mask], minlength=9).tolist()
    require(sum(result['age'])+sum(result['management'])+result['all'][0]
            + int((mask & ~sampled).sum()) == int(mask.sum()), 'cell balance')
    return result


def add_counts(total, new, weight=1):
    for key, values in new.items():
        target = total.setdefault(key, [0]*9)
        for i, n in enumerate(values):
            target[i] += n*weight


def history_tables(cells, origin, extra, trace, code, request, rows, tables):
    n = len(cells)
    require(cells.shape == (n, 3) and len(np.unique(cells, axis=0)) == n
            and trace.shape == (49, 5, n) and code.shape == origin.shape == (n,)
            and extra.shape == (34, n) and trace.dtype == extra.dtype == origin.dtype == bool
            and not (extra & origin).any() and (origin | extra.any(0)).all(), 'trace layout')
    windows = terminal(trace, code)
    s = counts(origin, code, windows, request['start'])
    request['terminal'] = s
    for row, m in zip(rows, extra, strict=True):
        e = row['terminal'] = counts(m, code, windows, row['extra'])
        require(all(sum(s[k])+sum(e[k]) == row['loss'][k] for k in ('age', 'management'))
                and s['all'][0]+e['all'][0] == row['required']-row['missing'], 'C11 gap')
    # A cell shared by actions contributes once per request within a stratum.
    # Across strata request unions overlap, so recompute the overall union too.
    groups = {('all', 'all'): rows}
    for k, group in split(rows, 'protocol').items():
        for y, sub in split(group, 'y').items():
            groups[k, y] = sub
    for key, sub in groups.items():
        tab = tables.setdefault(key, dict(requests=0, actions=0, start={}, extra={},
                                          action_start={}, action_extra={}))
        tab['requests'] += 1
        tab['actions'] += len(sub)
        add_counts(tab['start'], s)
        add_counts(tab['action_start'], s, len(sub))
        union = extra[[x['idx'] for x in sub]].any(0)
        add_counts(tab['extra'], counts(union, code, windows))
        for x in sub:
            add_counts(tab['action_extra'], x['terminal'])


def life_summary(folder, entries, records, g, requests, actions):
    indices = [i for i, r in enumerate(records) if r['protocol'] == 'counterfactual']
    require(len(indices) == 90 and indices == [x['index'] for x in entries]
            and len({records[i]['scene'] for i in indices}) == 22
            and sorted(Counter(records[i]['group'] for i in indices).values()) == [3]*30,
            'counterfactual cohort')
    groups = split(actions, 'trial')
    tables, sources = {}, Counter()
    for i, item in zip(indices, entries):
        path, data = folder/f'{i:04d}.json', folder/f'{i:04d}.npz'
        require(digest(path) == item['log'] and digest(data) == item['data'], 'life hashes')
        log = json.loads(path.read_bytes())
        final = g[i]['v3_log']
        require(log['state'] == final['state'] and len(log['history']) == final['updates'] == 49,
                'life state')
        sources.update(source_counts(log['history'], final))
        rows = groups[records[i]['trial']]
        with np.load(data, allow_pickle=False) as f:
            history_tables(**dict(f), request=requests[i], rows=rows, tables=tables)
    require(tables['all', 'all']['actions'] == 3060, 'life queries')
    free = tables['counterfactual', 'FREE']
    require([sum(free['action_start'][k])+sum(free['action_extra'][k])
             for k in ('age', 'management')] == [74951, 191], 'A2 FREE totals')
    result = defaultdict(dict)
    for (p, y), table in tables.items():
        result[p][y] = table
    return dict(frames=len(indices)*49, sources=sources, protocol=result,
                legend='start/extra once per request within stratum, action_* repeated per action. '
                       'all includes present (0), last loss mask (TTL 1, outside 2, conflict 4), '
                       'never written (8). age and management are A2 subsets. '
                       'Source masks use s_8 voxel replacement, s_9 slot loss, f_10+mask refresh.')


def main(out, base, geo, bounds, audit, cover, life, life_pin):
    pins = [A0, A1, BOUNDS, AUDIT, COVER, life_pin]
    roots = [base, geo, bounds, audit, cover, life]
    meta = [check(src, pin) for src, pin in zip(roots, pins, strict=True)]
    require(meta[3]['parents'][:2] == pins[:2] and meta[4]['parents'] == pins[:4]
            and meta[5]['parents'] == pins[:3], 'parent receipts')
    records, a, c = map(receipt, (base, audit, cover))
    g = verified(base, geo, records, 'geometry')
    b = verified(base, bounds, records, 'bounds')
    require(len({r['trial'] for r in records}) == 482 and len(a) == len(c) == 8402,
            'C11 populations')
    requests, rows = [], []
    for r, geometry, bound in zip(records, g, b, strict=True):
        i, j = len(rows), len(rows)+r['actions']
        request, actions = align(r, geometry, bound, a[i:j], c[i:j])
        requests.append(request)
        rows.extend(actions)
    starts = coverage(requests, 'start')
    totals = coverage(rows, 'extra')
    require(starts['unseen_gap'] == starts['applicable'] == 366 and len(rows) == 8402
            and totals['applicable'] == 8286 and totals['nonempty'] == 7938
            and totals['v3'] == dict(NA=116, REJECT=1252, UNKNOWN=7034)
            and totals['union']['full'] == [723, 723], 'C11 totals')
    protocol = {k: {y: coverage(sub, 'extra') for y, sub in split(group, 'y').items()}
                for k, group in split(rows, 'protocol').items()}
    require(protocol['counterfactual']['BLOCK']['union']['full'] == [48, 48], 'C11 BLOCK')
    stats = dict(legend='Intervals [lower, upper]. Full counts and scene rates exclude empty '
                        'regions and NA. Last and actual use shared recent upper bounds. '
                        'The pooled tables are accounting checks across protocols.',
                 requests=dict(all=starts, protocol={k: coverage(q, 'start')
                                                     for k, q in split(requests, 'protocol').items()}),
                 totals=totals, protocol=protocol,
                 life=life_summary(life, meta[5]['rows'], records, g, requests, rows))
    dump(out/'done.json', dict(parents=pins, index=dump(out/'private.json', rows),
                               requests=dump(out/'requests.json', requests),
                               summary=dump(out/'summary.json', stats)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:-1]), sys.argv[-1])

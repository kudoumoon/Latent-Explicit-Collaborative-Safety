"""Score the sealed residual sweep. All physical support queries are retrospective."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C7B_residual.predict import (
    C4, PRIOR, GPU, GEO, USE, index, read, sha, check, close)
from experiments.E4_67C7A_registration.score import MIRRORS, PANEL
from experiments.E4_67C6_readout.metrics import matching, prob
from experiments.E4_67C5_value.panel import EVENTS, WIDTHS
from experiments.E4_67C3_views.model import links, slots

REF = 'b82fa4b6ce6a01fc6371776520ffd8ca65f6e05ce0dc5599cc3b87ea96cb2114'
MAP = '037b147fa830fc637610c3de56cdf7d27e6e9f04bb1e943cc4e0c65c45fde363'
METHODS = ['full']+[f'r{k:02}' for k in range(1, 26)]+['axis', 'mean_only', 'kl_only']
NEAR = [1, 2, 3, 23, 24, 25]
FAR = list(range(4, 23))


def summary(groups, x):
    groups = np.asarray(groups)
    x = np.array(x, float)
    check(np.isfinite(x).all() and len(x) == len(groups) > 0, 'measure')
    v = np.array([x[groups == g].mean() for g in np.unique(groups)])
    leave = None
    if len(v) > 1:
        u = (v.sum()-v)/(len(v)-1)
        leave = [float(u.min()), float(u.max())]
    return dict(n=len(x), groups=len(v), total=float(x.sum()), macro=float(v.mean()),
                pos=int((x > 0).sum()), neg=int((x < 0).sum()), leave=leave,
                group_pos=int((v > 0).sum()), group_neg=int((v < 0).sum()))


def table(rows):
    g, _, _, values = zip(*rows)
    x = np.stack(values).astype(float)
    methods = dict(zip(METHODS[:x.shape[1]], x.T, strict=True))
    for name, sel in [('avg', list(range(1, 26))), ('near', NEAR), ('far', FAR)]:
        methods[name] = x[:, sel].mean(1)
    return {k: dict(**summary(g, v), diff=summary(g, x[:, 0]-v)) for k, v in methods.items()}


def evidence(s0, d, l0, support, cover):
    live = np.isfinite(s0)
    keep = live & support
    check(keep.any(), 'no readable witness')
    z = np.logaddexp.reduce(s0)

    def plus(mask):
        return l0+(np.logaddexp.reduce(s0+d*mask)-z)

    full = plus(live)
    rec = dict(only=plus(keep), without=plus(~keep), drop=full-plus(~keep),
               mass=np.exp(s0[keep]-z).sum(), n=int(keep.sum()))
    ctrl = matching(live, support, cover)
    if ctrl is not None:
        mask = np.zeros_like(keep)
        mask[ctrl] = True
        check(mask.sum() == keep.sum() and not (mask & keep).any(), 'match')
        rec.update(ctrl=plus(~mask), ctrl_drop=full-plus(~mask),
                   gap=np.abs(cover[ctrl]-cover[keep]).mean())
    return rec


def direction(d, a, b, x, y):
    return ((d[:, a, x]-d[:, b, x]).mean(1)-(d[:, a, y]-d[:, b, y]).mean(1))/2


def cross(mapping, n, support):
    check(mapping.shape == (len(slots(n)), 390), 'link size')
    any_link = np.zeros(n*390, bool)
    corroborated = np.zeros_like(support)
    for (a, b), row in zip(slots(n), mapping, strict=True):
        j = np.flatnonzero(row >= 0)
        src, dst = a*390+j, b*390+row[j]
        any_link[src] = True
        corroborated[:, src] |= support[:, src] & support[:, dst]
    return any_link, corroborated


def one(i, g, r, y, mapping, metrics, cases, common):
    labels, support = y['labels'], y['count'] > 0
    base, axis, bins = r['base'], r['axis'], r['bins']
    mask, cover = np.isfinite(base), bins.sum(-1)
    check(np.array_equal(mask, cover > 0) and mask.shape == support.shape, 'geometry')
    d = np.zeros((26, *mask.shape))
    d[:, mask] = r['deltas']
    link, corroborated = cross(mapping, base.shape[1]//390, support)
    z = np.vstack((r['logit'], axis, axis, axis))
    z[-2, USE] += r['mu'][0]
    z[-1, USE] += r['kl'][0]
    top = np.vstack((r['top'], base.argmax(1)))
    check(np.isfinite(z[:, USE]).all(), 'scores')

    def add(key, j, v):
        metrics[key].append([g, i, int(j), np.asarray(v, float)])

    for k, j in enumerate(np.flatnonzero(USE)):
        label = labels[j]
        alarm = z[:, j] >= 0
        block = label == 'BLOCK'
        pos = top[:, j]
        hit = support[j, pos]
        check(mask[j, pos].all(), 'top mask')
        add('brier', j, (prob(z[:, j])-block)**2)
        add(label, j, alarm)
        add('original_'+label if j == 0 else 'other_'+label, j, alarm)
        row = dict(g=g, i=i, j=int(j), label=label, l=axis[j], f=z[0, j],
                   mu=r['mu'][0, k], kl=r['kl'][0, k], a=int(pos[-1]), b=int(pos[0]))
        if block:
            add('top', j, hit)
            add('linked', j, hit & link[pos])
            add('corroborated', j, corroborated[j, pos])
            if support[j].any():
                add('supported', j, hit)
                add('alarm_supported', j, alarm)
                if (support[j] & mask[j]).any():
                    row.update(evidence(base[j], d[0, j], axis[j], support[j], cover[j]))
            else:
                add('alarm_missing', j, alarm)
            row.update(s=int(support[j].any()), ah=int(hit[-1]), fh=int(hit[0]),
                       ac=int(corroborated[j, pos[-1]]), fc=int(corroborated[j, pos[0]]))
        cases.append(row)
    for a, b in MIRRORS:
        if {labels[a], labels[b]} == {'BLOCK', 'FREE'}:
            if labels[b] == 'BLOCK':
                a, b = b, a
            margin = z[:, a]-z[:, b]
            add('rank', a, (margin > 0)+.5*(margin == 0))
            add('margin', a, margin)
        if not labels[a] == labels[b] == 'BLOCK':
            continue
        x, v = support[a] & ~support[b], support[b] & ~support[a]
        success = x[top[:, a]] & v[top[:, b]]
        add('dual', a, success)
        if not (x.any() and v.any()):
            continue
        add('exclusive', a, success)
        active = mask[a] & mask[b]
        x, v = x & active, v & active
        if not (x.any() and v.any()):
            continue
        add('common_top', a, success)
        gap = direction(d, a, b, x, v)
        add('direction', a, gap)
        qa, qb = bins[a].astype(np.int64), bins[b].astype(np.int64)
        different = (qa*cover[b, :, None] != qb*cover[a, :, None]).any(1)
        common.append(dict(g=g, i=i, a=a, b=b, nx=int(x.sum()), ny=int(v.sum()),
                           dx=int(different[x].sum()), dy=int(different[v].sum()),
                           value=gap[0], win=float(((gap[0] > gap[1:])+
                           .5*(gap[0] == gap[1:])).mean())))


def event(r):
    return ('+' if r['f'] >= 0 else '-')+('+' if r['l'] >= 0 else '-')


def describe(rows):
    g = [r['g'] for r in rows]

    def stats(fn):
        return summary(g, [fn(r) for r in rows])

    return dict(mu=stats(lambda r: r['mu']), kl=stats(lambda r: r['kl']),
                delta=stats(lambda r: r['f']-r['l']),
                mean_alarm=stats(lambda r: r['l']+r['mu'] >= 0),
                kl_alarm=stats(lambda r: r['l']+r['kl'] >= 0),
                changed=stats(lambda r: r['a'] != r['b']),
                top=Counter(f"{r['ah']}{r['fh']}" for r in rows if 'ah' in r),
                cross=Counter(f"{r['ac']}{r['fc']}" for r in rows if 'ac' in r))


def witnesses(rows):
    g = [r['g'] for r in rows]
    matched = [r for r in rows if 'ctrl' in r]
    out = dict(n=len(rows), matched=len(matched))
    if rows:
        for key in ('drop', 'only', 'without', 'mass'):
            out[key] = summary(g, [r[key] for r in rows])
        out['only_alarm'] = sum(int(r['only'] >= 0) for r in rows)
        out['without_alarm'] = sum(int(r['without'] >= 0) for r in rows)
        out['only_and_needed'] = sum(int(r['only'] >= 0 > r['without']) for r in rows)
    if matched:
        out['without_ctrl_alarm'] = sum(int(r['ctrl'] >= 0) for r in matched)
        out['vs_ctrl'] = summary([r['g'] for r in matched],
                                 [r['drop']-r['ctrl_drop'] for r in matched])
        out['gap'] = summary([r['g'] for r in matched], [r['gap'] for r in matched])
    return out


def detail(cases, common):
    subsets = defaultdict(list)
    for r in cases:
        subsets[r['label']].append(r)
        if r['label'] == 'BLOCK':
            subsets['supported' if r['s'] else 'missing'].append(r)
        if r['j'] == 0:
            subsets['original_'+r['label']].append(r)
    tables = {}
    for k, rows in subsets.items():
        tables[k] = {'all': describe(rows)}
        for code in ('--', '-+', '+-', '++'):
            current = [r for r in rows if event(r) == code]
            if current:
                tables[k][code] = describe(current)
    evidence_rows = [r for r in cases if 'drop' in r]
    effects = {code: witnesses([r for r in evidence_rows if code == 'all' or event(r) == code])
               for code in ('all', '--', '-+', '+-', '++')}
    win = summary([c['g'] for c in common], [c['win']-.5 for c in common])
    return dict(transitions_full_axis=tables, witness=effects, common_win_minus_half=win,
                q_var_both=sum(bool(c['dx'] and c['dy']) for c in common))


def contrast(v):
    results = []
    for j in (1, 3, 5):
        side = v[:, [j, j+1], [0, 1]]
        other = v[:, [j, j+1], [1, 0]]
        results.append((side-other).ravel())
    return np.stack(results)


def intervention(panel):
    check(EVENTS == ('static', 'remove0', 'remove1', 'color0', 'color1', 'move0', 'move1'),
          'events')
    h = panel['blocks'].reshape(24, 7, 3, 2, 2, 8)
    close(h[:, :, 0], h[:, :, 1]+h[:, :, 2])
    signals = {'rgb': contrast(panel['rgb'].reshape(24, 7, 2))}
    for m, name in enumerate(('full', 'axis', 'r')):
        for t, slot in enumerate(('4', '8')):
            x = h[:, :, m, t]
            signals[name+slot] = contrast(np.linalg.norm(x-x[:, :1], axis=-1))
    radius = np.rint(np.tile(np.array(WIDTHS).ravel(), 6)*1000).astype(int)
    group = np.repeat(np.arange(6), 8)
    results = {}
    for name, (remove, color, move) in signals.items():
        vals = dict(remove=remove, color=color, move=move, remove_color=remove-color,
                    move_color=move-color)
        results[name] = {}
        for k, v in vals.items():
            rows = {'all': summary(group, v)}
            for w in (8, 12, 24):
                rows[str(w)] = summary(group[radius == w], v[radius == w])
            results[name][k] = rows
    return results, {k: v.tolist() for k, v in signals.items()}


def save(out, name, o):
    with (out/name).open('x') as f:
        json.dump(o, f, allow_nan=False, indent=2 if name == 'summary.json' else None)


def main(out, geom, pred, pa, maps, pin):
    ix = index(pred, pin)
    check((ix['c4'], ix['prior'], ix['gpu'], ix['geo']) == (C4, PRIOR, GPU, GEO), 'origins')
    check(sha(pa/'summary.json') == REF and (pa/'exit').read_text().strip() == '0', 'reference')
    ref = json.loads((pa/'summary.json').read_bytes())['stats']
    gi, li = index(geom, PANEL), index(maps, MAP)
    check(set(ix['files']) == set(li) == {i for i in gi if gi[i]['split'] == 'dev'}, 'scope')
    metrics, cases, common = defaultdict(list), [], []
    for i, digest in ix['files'].items():
        r = read(pred, i+'.npz', digest)
        y = read(geom, i+'.eval.npz', gi[i]['evaluation'])
        one(i, gi[i]['group'], r, y, links(maps, i, li), metrics, cases, common)
    required = dict(brier=759, BLOCK=139, FREE=617, CONTACT=3, top=139, supported=105,
                    alarm_missing=34, dual=37, exclusive=23, common_top=10, rank=55,
                    original_BLOCK=8, original_FREE=14, original_CONTACT=1)
    check(all(len(metrics[k]) == n for k, n in required.items()) and len(common) == 10, 'counts')
    stats = {k: table(rows) for k, rows in metrics.items()}
    for k in set(stats) & set(ref):
        for name in ('full', 'axis'):
            for key in ('total', 'macro'):
                close(stats[k][name][key], ref[k]['methods']['joint/'+name][key])
    print('C7-A replayed', len(cases), len(common), flush=True)
    c5, events = intervention(read(pred, 'panel.npz', ix['c5']))
    rows = {k: [[g, i, j, v.tolist()] for g, i, j, v in values] for k, values in metrics.items()}
    save(out, 'private.json', dict(cases=cases, common=common, rows=rows, events=events))
    save(out, 'summary.json', dict(pred=pin, ref=REF, maps=MAP, stats=stats,
                                   detail=detail(cases, common), panel=c5))
    print('verified', len(ix['files']), 'development histories and 168 controlled records')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:6]), sys.argv[6])

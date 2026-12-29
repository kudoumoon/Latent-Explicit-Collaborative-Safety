"""E4.68-C. Paid rereads of one C5 command. Never query a longer movement.

Offline budgets are prefixes of separately charged exhaustive queues. A priority
or a local refutation cannot override V3. Only a measured strict point can.
"""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_68A_relation import replay as r
from experiments.E4_68B_value import controls, learn
from wms.safemove import require

SHAPE = r.c.SHAPE
DIRECT = (28, 56, 112)
EXTRA = (4, 28, 56)


def load(root, pairs):
    """B learn has other links and a location-free arm. Read only its split model."""
    require(pairs and not len(pairs) % 2, 'run/receipt pairs')
    models, pins = {}, {}
    for folder, pin in zip(pairs[::2], pairs[1::2]):
        path = Path(folder)
        stamp = r.m.check(path, pin)
        require(stamp['cache'] == r.serve.s.CACHE and stamp['seg'] == r.SEG
                and stamp['labels'] == r.m.PIN and stamp['epochs'] == learn.a.EPOCHS
                and stamp['capture'] == learn.prior(root, 'a68capture3')[1], 'training inputs')
        sensor = stamp['script'] == digest(controls.__file__)
        if sensor:
            require(stamp['model'] == digest(learn.__file__) and
                    stamp['sensor'] == digest(controls.sensors.__file__) and
                    stamp['seeds'] == list(learn.a.SEEDS), 'B sensory controls')
            source, trace = 'training', 'training.json'
            entries = [(mode+str(s), 'B_'+mode+str(s)) for mode in stamp['modes'] for s in stamp['seeds']]
        else:
            source, trace = 'fits', 'fits.json'
            arms = stamp['arms']
            if stamp['script'] == digest(learn.__file__):
                require('split' in arms, 'B split absent')
                arms = ['split']
            else:
                require(stamp['script'] == digest(Path(__file__).with_name('train.py')), 'C training code')
            require(stamp['seed'] in learn.a.SEEDS and arms, 'seed or arm')
            entries = [(a, a+str(stamp['seed'])) for a in arms]
        require(digest(path/trace) == stamp[source], 'training trace')
        fits = json.loads((path/trace).read_bytes())
        for key, name in entries:
            require(name not in models and key.isidentifier() and '__' not in name, 'duplicate or invalid arm')
            for k in range(6):
                ck = f'{key}_{k}.pt' if sensor else f'{key}{k}'
                require(fits[ck]['held'] == np.flatnonzero(r.c.old.FOLD == k).tolist(), 'held family')
            file = path/(key+'.npz')
            require(digest(file) == stamp['files'][file.name], 'prediction digest')
            with np.load(file, allow_pickle=False) as data:
                # Future forecasts and observed labels never enter this controller.
                pred = {a+'_'+b: data[a+'_'+b] for a in ('neutral', 'refute')
                        for b in ('event', 'source', 'q')}
            models[name] = prior(pred)
            pins[name] = pin
    return models, pins


def prior(pred):
    """Split logits. Column zero precedes any paid reading."""
    for key, x in pred.items():
        tail = () if key.endswith('_event') else (9,)
        require(x.shape == (336, 3, 10, *tail) and np.isfinite(x).all(), 'invalid split logits')
    p = expit(np.logaddexp.accumulate(pred['neutral_event'][:, :, 0], axis=1))
    site = np.logaddexp.accumulate(pred['neutral_source'][:, :, 0], axis=1)
    return dict(pred=pred, risk=p.reshape(SHAPE), site=site.reshape(*SHAPE, 9),
                q=expit(pred['neutral_q'][:, :, 0]).reshape(*SHAPE, 9))


def posterior(pred, first, bank):
    """Only misses. One paid tile yields its own rays through the requested prefix.

    A .6 m request can use that tile's .4/.6 m local flags, even if the .4 m
    request independently chose another tile. It cannot see the .8 m flag.
    """
    active = first[1] == 0
    risk = np.full(active.shape, -1.)
    site, q = np.full((2, *active.shape, 9), -1.)
    bits = np.full(active.shape, -1, dtype=np.int16)
    for j in range(3):
        i, s = np.where(active[..., j])
        a = first[0, i, s, j]
        ix = i, s, j
        t = np.arange(j+1)
        flags = bank['refuted'][i[:, None], s[:, None], t, a[:, None]]
        require(np.array_equal(flags[:, j], first[2][ix]), 'reply binding')
        bits[ix] = flags @ (1 << t)

        def value(name):
            k = (2*i+s)[:, None], t, (1+a)[:, None]
            return np.where(flags if name == 'event' else flags[..., None],
                            pred['refute_'+name][k], pred['neutral_'+name][k])

        risk[ix] = expit(np.logaddexp.reduce(value('event'), axis=1))
        site[ix] = np.logaddexp.reduce(value('source'), axis=1)
        q[ix] = expit(value('q')[:, -1])
    return dict(risk=risk, site=site, q=q, flags=bits)


def choose(score, paid=None):
    require(score.shape[-1] == 9 and np.isfinite(score).all(), 'nomination scores')
    if paid is not None:
        score = np.where(np.arange(9) == paid[0][..., None], -np.inf, score)
    return score.argmax(-1)


def initial(panel, models):
    """All first addresses fixed in advance. Geometry sees the current length only."""
    simple = r.c.simple(panel)
    low = panel['low'].swapaxes(-1, -2).astype(float)
    gap = -panel['gap'].swapaxes(-1, -2).astype(float)
    static = dict(geometry=(simple['geometry'], low), C16_RGB=(simple['C16_RGB'], low),
                  old_gap=(gap, gap))
    plans = {'center': np.full(SHAPE, r.CENTER)}
    for key, (score, _) in static.items():
        plans[key] = choose(score)
    for name, row in models.items():
        require(name not in plans and '__' not in name, 'reserved model name')
        require(row['risk'].shape == SHAPE and row['q'].shape == row['site'].shape == (*SHAPE, 9)
                and all(((0 <= row[k]) & (row[k] <= 1)).all() for k in ('risk', 'q')), 'prior')
        plans[name] = choose(row['site'])
        plans[name+'__q'] = choose(row['q'])
    return plans, static


def next_plans(first, static, models, bank):
    """Only the center trial explores all misses. Self retries need high prior risk
    and a checked miss with no local refutation on the requested movement.
    """
    center = first['center']
    plans = {}
    post = {}
    for key, (score, _) in static.items():
        plans['center__'+key] = (center[1] == 0, choose(score, center))
    for name, row in models.items():
        for stage, paid in (('self', first[name]), ('center', center)):
            prefix = stage+'__'+name
            after = posterior(row['pred'], paid, bank)
            post[prefix] = after
            active = paid[1] == 0
            if stage == 'self':
                active &= (paid[2] == 0) & (row['risk'] >= .5)
                for key, (score, _) in static.items():
                    plans[prefix+'__'+key] = active, choose(score, paid)
            plans[prefix+'__prior'] = active, choose(row['site'], paid)
            plans[prefix+'__post'] = active, choose(after['site'], paid)
            if stage == 'center':
                plans[prefix+'__q'] = active, choose(after['q'], paid)
    return plans, post


def schedule(first, second, score, *, center=False, gate=None):
    """Physical ranks are one-based. A budget can end between the two purchases.

    For an independent gate there is no pooling. A nonzero rank marks a purchase.
    For queues, every later request must wait for any immediate retry to finish.
    """
    allow, retry = first[0] >= 0, second[0] >= 0
    require(not (retry & ((first[1] != 0) | (second[0] == first[0]))).any(), 'invalid second read')
    ranks = np.zeros((2, *allow.shape), np.int32)
    if gate is not None:
        require(not (gate[0] & ~allow).any() and not (gate[1] & ~(retry & gate[0])).any(),
                'invalid gate')
        ranks[0], ranks[1] = gate
        first = np.where(gate[0], first, -1)
        second = np.where(gate[1], second, -1)
    else:
        valid = retry if center else allow
        require(score.shape == allow.shape and np.isfinite(score[valid]).all(), 'queue priority')
        idx = np.flatnonzero(valid)
        order = idx[np.argsort(-score.ravel()[idx], kind='stable')]
        if center:
            ranks[0][allow] = np.arange(1, allow.sum()+1)
            ranks[1].flat[order] = allow.sum()+1+np.arange(len(order))
        else:
            extra = retry.ravel()[order].astype(int)
            end = np.cumsum(1+extra)
            ranks[0].flat[order] = end-extra
            ranks[1].flat[order] = end*extra
    return dict(first=first, second=second, ranks=ranks, score=score)


def dispatch(first, second, static, models, post):
    """Compare prioritization at identical addresses and address choice at identical priority."""
    center = first['center']
    empty = np.full_like(center, -1)
    passed = center[0] >= 0
    no = np.zeros_like(passed)
    arms = {'gate__center': schedule(center, empty, None, gate=(passed, no))}
    for key, (_, signal) in static.items():
        a, b = first[key], second['center__'+key]
        arms['direct__'+key] = schedule(a, empty, r.serve.pick(signal, a[0]))
        arms['center__'+key] = schedule(center, b, r.serve.pick(signal, b[0]), center=True)
    for name, row in models.items():
        a = first[name]
        p = row['risk']
        q = r.serve.pick(row['q'], a[0])
        high, evidence = passed & (p >= .5), passed & (q >= .5)
        union = high | evidence
        follow = high & (a[1] == 0) & (a[2] == 0)
        for rule, mask in [('risk', high), ('q', evidence), ('union', union)]:
            arms[f'gate__{name}__{rule}'] = schedule(a, empty, None, gate=(mask, no))
        for loc in ('prior', 'post', *static):
            b = second[f'self__{name}__{loc}']
            arms[f'gate__{name}__retry_{loc}'] = schedule(a, b, None, gate=(union, follow))
        b = second[f'self__{name}__post']
        arms[f'gate__{name}__risk_retry'] = schedule(a, b, None, gate=(high, follow))
        pure = first[name+'__q']
        for key, paid, score in [('risk', a, p), ('q', a, q), ('pq', a, p*q),
                                  ('q_only', pure, r.serve.pick(row['q'], pure[0])),
                                  ('risk_geometry', first['geometry'], p),
                                  ('risk_C16_RGB', first['C16_RGB'], p)]:
            arms[f'direct__{name}__{key}'] = schedule(paid, empty, score)
        for key, score in [('risk', p), ('pq', p*q)]:
            arms[f'direct__{name}__{key}_retry'] = schedule(a, b, score)

        after = post['center__'+name]
        miss = center[1] == 0
        clean = miss & (center[2] == 0)
        fixed = second['center__C16_RGB']
        for loc in ('prior', 'post'):
            paid = second[f'center__{name}__{loc}']
            for era, reading in [('prior', row), ('post', after)]:
                prob = reading['risk']
                chance = r.serve.pick(reading['q'], paid[0])
                for metric, score in [('risk', prob), ('q', chance), ('pq', prob*chance)]:
                    key = f'center__{name}__{era}_{metric}_at_{loc}'
                    arms[key] = schedule(center, paid, score, center=True)
                arms[f'gate__{name}__center_{era}_at_{loc}'] = schedule(
                    center, paid, None, gate=(passed, clean & (prob >= .5)))
        pure = second[f'center__{name}__q']
        arms[f'center__{name}__q_only'] = schedule(
            center, pure, r.serve.pick(after['q'], pure[0]), center=True)
        for era, reading in [('prior', row), ('post', after)]:
            key = f'center__{name}__{era}_risk_at_C16_RGB'
            arms[key] = schedule(center, fixed, reading['risk'], center=True)
    return arms


def concentration(mask):
    index = np.where(mask)[0]
    return dict(actions=len(index), histories=len(np.unique(index)), layouts=len(np.unique(index//7)),
                by_family=np.bincount(index//28, minlength=6).tolist(),
                by_layout=np.bincount(index//7, minlength=24).tolist())


def profile(arm, base, truth, cap=None, center=False):
    """The rank filter applies independently to both purchases before a verdict."""
    a, b = arm['first'], arm['second']
    rank = arm['ranks']
    x, y = rank > 0 if cap is None else (rank > 0) & (rank <= cap)
    calls = int(x.sum()+y.sum())
    require((cap is None or calls == cap) and not (y & ~x).any() and
            not (x & (base != 'PASS')).any(), 'receipt budget')
    first, second = x & (a[1] > 0), y & (b[1] > 0)
    final = np.where(first | second, 'REJECT', base)
    danger = truth == 'PENETRATION'
    clean = x & (a[1] == 0) & (a[2] == 0)
    summary = dict(r.d.counts(truth, base, final),
                   first=int(x.sum()), second=int(y.sum()), total=calls, pixels=1024*calls,
                   fixed_first=int((first & danger).sum()), fixed_second=int((second & danger).sum()),
                   clean_miss=int(clean.sum()), refuted=int((x & (a[2] == 1)).sum()),
                   after_refuted=int((y & (a[2] == 1)).sum()),
                   fixed_after_refuted=int((second & (a[2] == 1) & danger).sum()),
                   fixed_by_family=concentration((first | second) & danger)['by_family'],
                   second_by_family=concentration(second & danger)['by_family'])
    # Ties in the one-tile queues use all receipts of their own exhaustive arm.
    # A retry can consume two positions, so a single cut statistic is invalid there.
    if cap is not None and (center or not rank[1].any()):
        n = cap-int(x.sum()) if center else cap
        paid = b if center else a
        valid = paid[0] >= 0
        if n:
            summary['tie_variable_fixed'] = r.serve.tie_stats(
                arm['score'][valid], (danger & (paid[1] > 0))[valid], n)
    return summary


def budgets(arms, models):
    """Freeze the matched-cost points without the reference labels."""
    passes = int(arms['gate__center']['ranks'].sum())
    matched = {n: int(arms[f'gate__{n}__retry_post']['ranks'].sum()) for n in models}
    for key, arm in arms.items():
        stage, name = key.split('__', 1)
        if stage == 'gate':
            continue
        if stage == 'center':
            caps = [passes+n for n in EXTRA]
        else:
            model = name.split('__')[0]
            actual = [matched[model]] if model in matched else matched.values()
            # A one-read baseline cannot spend more than the number of V3 permits.
            caps = sorted(set(DIRECT) | {n for n in actual if n <= passes})
        arm['caps'] = caps
    return matched


def evaluate(arms, base, truth, matched):
    center = arms['gate__center']['first']
    remaining = (center[1] == 0) & (truth == 'PENETRATION')
    result = dict(V3=r.d.counts(truth, base, base), center_misses=concentration(remaining),
                  center_unrefuted=concentration(remaining & (center[2] == 0)),
                  matched_calls=matched, gate={}, direct={}, center={})
    for key, arm in arms.items():
        stage, name = key.split('__', 1)
        if stage == 'gate':
            result[stage][name] = profile(arm, base, truth)
        else:
            result[stage][name] = {str(n): profile(arm, base, truth, n, stage == 'center')
                                   for n in arm['caps']}
    return result


def ledger(out, base, ids, truth, models, arms, post):
    """Primary gate and center-first high-prior gate, including all skipped actions."""
    with (out/'dispatch_requests.csv').open('x', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow('model stage history side prefix truth V3 p proposal q first count1 refuted1 '
                        'refuted_bits post_p post_site post_q second count2 refuted2 final'.split())
        for name, row in models.items():
            for stage, rule in [('self', 'retry_post'), ('center', 'center_prior_at_post')]:
                arm = arms['gate__'+name+'__'+rule]
                after = post[stage+'__'+name]
                a, b = arm['first'], arm['second']
                proposal = choose(row['site']) if stage == 'self' else a[0]
                next_site = choose(after['site'], a)
                for ix in np.ndindex(base.shape):
                    i, s, j = ix
                    tiles = ids[i, s]
                    k = proposal[ix]
                    prior_info = [tiles[k], row['q'][ix][k]] if base[ix] == 'PASS' else ['', '']
                    first, second = arm['ranks'][:, i, s, j]
                    read, update, follow = ['']*3, ['']*4, ['']*3
                    label = base[ix]
                    if first:
                        count, flag = a[1:, i, s, j]
                        read = [tiles[k], count, flag]
                        if count:
                            label = 'REJECT'
                        else:
                            loc = next_site[ix]
                            update = [after['flags'][ix], after['risk'][ix], tiles[loc], after['q'][ix][loc]]
                    if second:
                        k, count, flag = b[:, i, s, j]
                        follow = [tiles[k], count, flag]
                        if count:
                            label = 'REJECT'
                    writer.writerow([name, stage, *ix, truth[ix], base[ix], row['risk'][ix],
                                     *prior_info, *read, *update, *follow, label])
    return digest(out/'dispatch_requests.csv')


def disagreements(out, base, ids, truth, arms):
    """Index into exhaustive receipts for all V3 unsafe passes and any added normal rejection."""
    path = out/'dispatch_disagreements.csv'
    with path.open('x', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow('policy history side prefix truth priority rank1 tile1 count1 refuted1 '
                        'rank2 tile2 count2 refuted2'.split())
        for name, arm in arms.items():
            if name.startswith('gate__'):
                continue
            a, b = arm['first'], arm['second']
            valid = (base == 'PASS') & ((truth == 'PENETRATION') | (a[1] > 0) | (b[1] > 0))
            for i, s, j in zip(*np.where(valid)):
                ix = i, s, j
                r1, r2 = arm['ranks'][:, i, s, j]
                has_score = not name.startswith('center__') or r2
                rest = [r2, ids[i, s, b[0][ix]], b[1][ix], b[2][ix]] if r2 else ['']*4
                writer.writerow([name, *ix, truth[ix], arm['score'][ix] if has_score else '',
                                 r1, ids[i, s, a[0][ix]], a[1][ix], a[2][ix], *rest])
    return digest(path)


def audit(out, root, panel, bank, first, second):
    """Deduplicate the physical audit only. Include all shorter paths of the same paid tile."""
    checks = {k+'__paid': v for k, v in second.items()}
    for name, paid in first.items():
        checks['first__'+name+'__paid'] = paid
        for j in (1, 2):
            # These are extra geometric checks on rays already purchased at j.
            pos = np.full_like(paid, -1)
            pos[0, ..., :j] = np.where(paid[1, ..., j] == 0, paid[0, ..., j], -1)[..., None]
            checks[f'prefix{j}__{name}__paid'] = pos
    _, peak = r.physical(out, root, panel, {}, bank, checks, first['center'])
    return peak


def run(out, root, cache, seg, labels, models):
    meta = r.m.check(cache, r.serve.s.CACHE)
    require(digest(cache/'panel.npz') == meta['panel'], 'cache digest')
    with np.load(cache/'panel.npz', allow_pickle=False) as data:
        panel = {k: data[k] for k in ('base', 'ids', 'low', 'gap', 'RGB')}
    base, ids = panel['base'], panel['ids']
    require(base.shape == SHAPE and (base == 'PASS').sum() == 640
            and np.isin(base, r.d.OUTCOMES).all() and ids.shape == (168, 2, 9)
            and all(np.unique(x).size == 18 for x in ids), 'C5 panel')
    files = {}

    def seal(name, arrays):
        files[name] = r.d.seal(out/name, arrays)

    plans, static = initial(panel, models)
    seal('dispatch_first.npz', dict(plans, base=base, ids=ids))
    info = r.m.check(seg, r.SEG)
    bank = r.m._npz(seg/'physical.npz', info['physical'], ('ids', 'counts', 'refuted'))
    require(info['cache'] == r.serve.s.CACHE and np.array_equal(bank['ids'], ids)
            and bank['counts'].shape == bank['refuted'].shape == (*SHAPE, 9), 'physical bank')
    first = {key: r.pay(base == 'PASS', site, bank) for key, site in plans.items()}
    next_sites, post = next_plans(first, static, models, bank)
    seal('dispatch_second.npz', {
        **{'first__'+k: v for k, v in first.items()},
        **{'site__'+k: np.where(active, site, -1) for k, (active, site) in next_sites.items()},
        **{'post__'+k+'__'+field: v for k, row in post.items() for field, v in row.items()}})
    second = {k: r.pay(active, site, bank) for k, (active, site) in next_sites.items()}
    arms = dispatch(first, second, static, models, post)
    matched = budgets(arms, models)
    seal('dispatch_paid.npz', {k+'__'+field: v for k, arm in arms.items() for field, v in arm.items()
                               if v is not None})
    peak = audit(out, root, panel, bank, first, second)
    files['replay_physical.jsonl'] = digest(out/'replay_physical.jsonl')

    # Outcome labels enter only after all choices, costs, replies and physical checks are sealed.
    target = learn.supplemental(labels, ids)
    require(np.array_equal(base, target['base']), 'V3 reference')
    truth = target['truth']
    seal('dispatch_reference.npz', target)
    report = evaluate(arms, base, truth, matched)
    files['dispatch_requests.csv'] = ledger(out, base, ids, truth, models, arms, post)
    files['dispatch_disagreements.csv'] = disagreements(out, base, ids, truth, arms)
    report.update(
        peak_v3_bytes=peak, lengths=r.d.LENGTHS, sources=dict(cache=r.serve.s.CACHE, seg=r.SEG,
        labels=r.m.PIN, panel=r.d.RUNS['panel'], replay=digest(r.__file__), script=digest(__file__)),
        scope='C5 development. One independent original Movement. No execution or memory write. '
              'Gate policies pay separately per action, with a 0.5 threshold. Self retry requires '
              'high prior p, zero hits and no local refutation for this length. A center gate '
              'starts with all permits. Local refutation is not a free-space proof.',
        costs='Direct and center are separate offline queues across six fitted families. Keys are '
              'total paid tiles including all center purchases where applicable. 1024 depth pixels '
              'per call, excluding inference and archive costs. Exhaustive arms provide independent '
              'prefixes and tie statistics. Positive ranks indicate payment, 0 means unissued. '
              'Gate ranks are binary. Ties break in history, side, prefix order.',
        rules='q uses the source nomination, q_only maximizes q. pq multiplies p and q. '
              'Geometry orders by coarse support. C16_RGB also breaks location ties by registered RGB. '
              'old_gap uses minimum old-depth clearance. Center queues admit every miss including '
              'local refutations. post and prior at the same site isolate priority changes. '
              'refuted_bits uses bit j for prefix j of that paid tile, never a later command.')
    return report, files


def main(out, root, cache, seg, labels, *pairs):
    models, pins = load(root, pairs)
    result, files = run(out, root, cache, seg, labels, models)
    files['summary.json'] = dump(out/'summary.json', result)
    print('sealed', dump(out/'done.json', dict(script=digest(__file__), files=files, models=pins)),
          flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:6]), *sys.argv[6:])

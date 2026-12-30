"""G case audit. Frozen scoring only. Keep row keys, labels and addresses private."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from .feedback import digest, seal
from .posterior import private_csv
from .surface_limit import ACCESS
from .surface_risk import G4, PRIOR, REPLIES, TARGETS, f, take
from .tickets import POST
from .compare import PUBLIC

BOUND = 'e0f32bd7fafc78c48082ac94f41287aa44a9ea7a3f2eccf9efd7434934530232'
LOCAL = 'b579583edd826890a8c31e0caf16a4fd38e2713d5f48c0942cc2a9788d960240'


def checked(folder, proof, file):
    stamp = folder/'done.json'
    f.check(digest(stamp) == proof, 'wrong run')
    path = folder/file
    f.check(digest(path) == json.loads(stamp.read_bytes())['files'][file], 'file digest')
    return path


def physical(rows, prior, y, contact, bank):
    records = [r for r in rows if r['method'] == 'value' and r['stage'] == 'one_of_four']
    f.check([(int(r['h']), int(r['d'])) for r in records] == list(np.ndindex(y.shape)), 'row keys')
    def field(k, dtype):
        return np.array([r[k] for r in records], dtype=dtype).reshape(y.shape)
    index = field('patch', int)
    a, b = np.indices(y.shape)
    f.check(((index >= 0) & (index < bank['hit'].shape[2])).all() and
            np.array_equal(prior, field('prior', float)) and np.array_equal(y, field('block', int))
            and np.array_equal(contact, field('contact', int)), 'scoring identity')
    ans = bank['hit'][a, b, index] + 2*bank['refute'][a, b, index]
    f.check(np.array_equal(field('response', int), ans), 'wrong response')
    return dict(early=prior, updated=field('posterior', float), code=ans, patch=index,
                ticket=field('rank', int), missing=field('missing', int), border=field('border', int))


def change(before, after, y, contact):
    """All transitions are warnings only. A CONTACT is a legal action."""
    before, after = before >= .5, after >= .5
    return {name: dict(total=int(mask.sum()), raised=int((mask & ~before & after).sum()),
                       cleared=int((mask & before & ~after).sum()), before=int((mask & before).sum()),
                       after=int((mask & after).sum()))
            for name, mask in [('block', y), ('free', ~y & ~contact), ('contact', contact)]}


def contrasts(action, y, p, hits):
    """Keep each ordered BLOCK→legal contrast once, including ties."""
    records = []
    def append(kind, h, d, j, e):
        f.check(y[h, d] and not y[j, e], 'orientation')
        records.append(dict(kind=kind, h=int(h), d=int(d), j=int(j), e=int(e),
                            located=int(hits[h, d]), **{k: float(v[h, d])-float(v[j, e])
                                                       for k, v in p.items()}))
    for i in range(0, len(y), 3):
        f.check(np.array_equal(action[i:i+3], np.repeat(action[i:i+1], 3, axis=0)), 'movement')
        for h in range(i, i+3):
            for d, e in f.equal_alt(action[h]):
                if y[h, d] != y[h, e]:
                    u, v = (d, e) if y[h, d] else (e, d)
                    append('action', h, u, h, v)
            for j in range(i, i+3):
                for d in np.flatnonzero(y[h] & ~y[j]):
                    append('history', h, d, j, d)
    return records


def margins(rows, keys):
    result = {}
    for kind in ('history', 'action'):
        subset = [r for r in rows if r['kind'] == kind]
        result[kind] = {}
        for name, seq in [('all', subset), ('located', [r for r in subset if r['located']])]:
            wins = {k: sum(r[k] > 0 for r in seq) for k in keys}
            ties = {k: sum(r[k] == 0 for r in seq) for k in keys}
            result[kind][name] = dict(n=len(seq), wins=wins, ties=ties)
    return result


def main(out, public, target, replies, mapped, early, post, access, bound, norm):
    for file, stamp in [(public, PUBLIC), (target, TARGETS), (replies, REPLIES),
                        (mapped/'learned.npz', G4), (early/'early.npz', PRIOR)]:
        f.check(digest(file) == stamp, 'edition')
    with np.load(public) as raw, np.load(target) as t, np.load(mapped/'learned.npz') as pred:
        action = raw['action']
        truth = f.labels(t)
        picks, points = f.nominations(pred)
        cases = f.cases(truth, picks, points)
        y, contact = truth['y'], truth['contact']
    with np.load(early/'early.npz') as raw, np.load(replies) as bank:
        with checked(post, POST['depth'], 'scored.csv').open(newline='') as fp:
            base = physical(csv.DictReader(fp), raw['risk'], y, contact, bank)
        with np.load(checked(access, ACCESS, 'score_geometry.npz')) as data:
            ids, path = data['ids'], data['path']
            hit, center, rank = data['hit'], data['center'], data['rank']
            direct = take(bank['hit'], ids)
            f.check(np.array_equal(rank, cases['full_rank']) and np.array_equal(data['y'], y)
                    and np.array_equal(data['contact'], contact)
                    and np.array_equal(center, bank['center']) and np.array_equal(hit, direct.any(2)),
                    'joint case verification')
            ticket = np.where(hit, direct.argmax(2)+1, 0)
    with np.load(checked(norm, LOCAL, 'blind_geometry.npz')) as data:
        f.check(np.array_equal(data['ids'], ids) and np.array_equal(path[0], data['mean_risk'])
                and np.array_equal(path[4], data['mean_global_measured']), 'prefix endpoints')
        proxy, measured = data['mean_local_center'], data['mean_local_measured']
    with np.load(checked(bound, BOUND, 'private.npz')) as data:
        upper, relaxed = data['geometry'][2], data['any_four'][2]
        f.check(abs(data['geometry'][1]-path[0]).max() < 1.e-5, 'reach identity')
    active = truth['kind'] == 1
    located = active & (rank > 0)
    risks = dict(mapped=cases['risk'], before=path[0], real=path[4], proxy=proxy,
                 local=measured, early=base['early'], updated=base['updated'])
    pairs = contrasts(action, y, risks, located)
    counts = margins(pairs, risks)
    for k, n in [('action', 208), ('history', 90)]:
        f.check(counts[k]['all']['n'] == n, 'pair count')
    rows = []
    for h, d in np.ndindex(y.shape):
        match_rank = int(rank[h, d])
        top = picks['full'][h, d]
        t, patch = divmod(int(top[match_rank-1 if match_rank else 0]), f.SIZE)
        record = dict(h=h, d=d, danger=int(y[h, d]), contact=int(contact[h, d]),
                      kind=int(truth['kind'][h, d]), available=int(cases['full_available'][h, d]),
                      rank=match_rank, matched_or_first_frame=f.TAPS[t], matched_or_first_patch=patch,
                      center=int(center[h, d]), extra_rank=int(ticket[h, d]),
                      first_extra_patch=int(ids[h, ticket[h, d]-1]) if hit[h, d] else -1,
                      upper=float(upper[h, d]), relaxed=float(relaxed[h, d]))
        record.update({k: float(v[h, d]) for k, v in {**base, **risks}.items()})
        record.update({f'prefix{i}': float(v[h, d]) for i, v in enumerate(path)})
        rows.append(record)
    private_csv(out/'actions.csv', rows)
    private_csv(out/'pairs.csv', pairs)
    stats = {}
    for key, mask in [('paid_only', ~center & hit), ('no_center', ~center),
                      ('active_hit', located), ('no_direct_danger', y & (truth['kind'] == 0)),
                      ('all', np.ones_like(y))]:
        stats[key] = {k: change(path[0][mask], score[mask], y[mask], contact[mask])
                      for k, score in [('full', path[4]), ('local', measured), ('mapped', cases['risk'])]}
        missed = mask & y & (path[0] < .5)
        stats[key].update(missed=int(missed.sum()), fixed_possible=int((missed & (upper >= .5-1.e-5)).sum()),
                          any_possible=int((missed & (relaxed >= .5-1.e-5)).sum()))
    transitions = {}
    for code in range(4):
        mask = base['code'] == code
        transitions[str(code)] = change(base['early'][mask], base['updated'][mask], y[mask], contact[mask])
    seal(out, cases=len(rows), pairs=counts, geometry=stats, depth_post=transitions,
         active_all=int(active.sum()), active_taps=int((active & cases['full_available']).sum()),
         located=int(located.sum()), denominator='G4 locations, G6 depth, G9 surface. Warning only.',
         bound=BOUND, access=ACCESS, local=LOCAL, depth=POST['depth'],
         targets=TARGETS, replies=REPLIES, mapped=G4, early=PRIOR,
         files={s: digest(out/s) for s in ('actions.csv', 'pairs.csv')})


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

"""python -m experiments.E4_68L_evidence.batch OUT P0 P1 P2 PREP ROUTE_B_P0 DUAL"""
from pathlib import Path
import json
import sys

import numpy as np

from wms.smb_batch import BatchP0, PINS, ROUTE, require
from wms.smb_batch_streams import materialize, _private
from experiments.E4_68F_relations.score import digest
from experiments.E4_68G_relations.compare import PUBLIC
from experiments.E4_68J_evidence.owners import states, interval
from .dual import keys, layers


def join(out, bank, p0, prep, dual):
    require(digest(prep/'public.npz') == PUBLIC, 'version of F3')
    rows = [bank.actions[m['k']] for m in bank.f3]
    actions = np.array([json.loads(r['command_cv_m']) for r in rows]).reshape(39, 34, 3)
    with np.load(prep/'public.npz') as z:
        require(np.array_equal(z['action'], actions), 'history ordering')
    with np.load(p0/'scoring/YueTao_targets.npz') as z:
        for c, name in [('BLOCK', 'y'), ('CONTACT', 'contact')]:
            require(np.array_equal(z[name].ravel(), [r['label'] == c for r in rows]), 'label')
    different = {}
    with np.load(p0/'scoring/J/owners.npz') as z:
        for owner in ('fixed', 'active'):
            a = np.array([interval(json.loads(r[owner+'_gap_m']), owner) for r in rows])
            b = z[owner].reshape(-1, 2)
            require(np.all(a[:, 0] <= b[:, 1]) and np.all(b[:, 0] <= a[:, 1])
                    and np.array_equal(states(a), states(b)), 'inconsistent source state')
            different[owner] = int(np.any(a != b, axis=1).sum())
    summary = json.loads((dual/'done.json').read_bytes())
    require(digest(dual/'quads.jsonl') == summary['files']['quads.jsonl']['sha256'], 'quad roster')
    quads = [json.loads(s) for s in (dual/'quads.jsonl').read_text().splitlines()]
    with _private(out/'paired.jsonl') as stream:
        for q in quads:
            four = [rows[34*h+d] for h, d in keys(q)]
            require(len({r['parent'] for r in four}) == 1, 'scene mismatch')
            q.update(aliases=[r['k'] for r in four], floor=[r['floor'] for r in four],
                     original=any(r['role'] == 'ORIGINAL' for r in four),
                     supported=all(r['floor'] == 'OK' for r in four))
            print(json.dumps(q, allow_nan=False), file=stream)
    return dict(f3=1326, source_interval_changes=different, disjoint=0, class_changes=0,
                dual=digest(dual/'done.json'),
                slices={k: dict(n=len(v), supported=sum(q['supported'] for q in v),
                                any_original=sum(q['original'] for q in v),
                                support_parents=len({q['h']//3 for q in v if q['supported']}))
                        for k, v in layers(quads).items()})


def main(out, p0, p1, p2, prep, route, dual):
    out.mkdir(exist_ok=True, parents=True)
    bank = BatchP0(p0, route)
    with _private(out/'p0.jsonl') as stream:
        for row in bank.index():
            print(json.dumps(row), file=stream)
    report = dict(pins=PINS, route=ROUTE, p0=bank.stats(), alignment=join(out, bank, p0, prep, dual))
    report['probes'] = bank.verify_observations()
    report.update(materialize(p1, p2, out))
    report['files'] = {name: digest(out/name) for name in
                       ('p0.jsonl', 'paired.jsonl', 'p1.jsonl', 'p2.jsonl')}
    with (out/'done.json').open('x') as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
    print(report['p0'], report['p1'], report['p2'])


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

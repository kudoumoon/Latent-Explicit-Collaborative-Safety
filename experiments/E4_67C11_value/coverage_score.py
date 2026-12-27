"""A2. Compare per-cell visibility bounds with frozen decision queries."""
from collections import Counter
from pathlib import Path
import sys
import json

from .intake import dump, digest
from .replay import receipt
from .audit_score import verified, split
from wms.safemove import require

FACTORS = ('unseen', 'invalid', 'clearance', 'sampling', 'age', 'management')


def decompose(a, b, actual):
    n = a['cells']+b['cells']
    require(n == actual['required'], 'required count')
    levels = [n, *[a['union'][k]+b['union'][k] for k in ('seen', 'valid', 'clear')],
              a['sampled']['clear']+b['sampled']['clear'],
              a['recent']['clear']+b['recent']['clear'], n-actual['missing']]
    gaps = [x-y for x, y in zip(levels, levels[1:])]
    require(min(gaps) >= 0 and sum(gaps) == actual['missing'], 'opportunity bound contradicted')
    return dict(zip(FACTORS, gaps))


def summary(rows):
    valid = [r for r in rows if r['applicable']]
    return dict(n=len(rows), applicable=len(valid), scenes=len({r['scene'] for r in valid}),
                start_unseen=sum(r['start_unseen'] for r in valid),
                start_gap=sum(r['start_gap'] for r in valid),
                no_extra=sum(r['no_extra'] for r in valid),
                extra_unseen=sum(r['extra_unseen'] for r in valid),
                extra_gap=sum(r['extra_gap'] for r in valid),
                both_full=sum(not r['extra_gap'] and not r['start_gap'] for r in valid),
                missing_cells=sum(r['missing'] for r in valid),
                causes={k: sum(r['loss'][k] for r in valid) for k in FACTORS})


def score(out, base, geo, bounds, scored):
    records = receipt(base)
    g = verified(base, geo, records, 'geometry')
    b = verified(base, bounds, records, 'bounds')
    cases = receipt(scored)
    parents = json.loads((scored/'done.json').read_bytes())['parents']
    require(parents[:2] == [digest(q/'done.json') for q in (base, geo)], 'A1 parent mismatch')
    require(len(cases) == 8402, 'A1 candidates')
    it = iter(cases)
    results = []
    starts = Counter()
    for i, r in enumerate(records):
        start = b[i]['bounds_log']['start']
        if start:
            starts['requests'] += 1
            starts['start_unseen'] += int(start['union']['seen'] < start['cells'])
            starts['start_incomplete'] += int(start['union']['clear'] < start['cells'])
            require(b[i]['bounds_log']['terminal_blind']['z_m'] < .05, 'terminal blind')
        for j, (action, v) in enumerate(zip(b[i]['bounds'], g[i]['v3'], strict=True)):
            row = next(it)
            final = g[i]['last'][j]
            if not final['unsupported']:
                require(final['missing'] >= 1 and final['decision'] != 'PASS', 'last frame bound')
            require(row['trial'] == r['trial'] and row['idx'] == j
                    and row['missing'] == v['missing'], 'A1 pair')
            info = dict(trial=row['trial'], idx=j, protocol=row['protocol'],
                        scene=r['scene'], y=row['y'], applicable=False)
            if not action['unsupported'] and not v['unsupported']:
                ex = action['extra']
                info.update(applicable=True, loss=decompose(start, ex, v),
                            missing=v['missing'], start_unseen=start['union']['seen'] < start['cells'],
                            start_gap=start['union']['clear'] < start['cells'],
                            no_extra=not ex['cells'], extra_unseen=ex['union']['seen'] < ex['cells'],
                            extra_gap=ex['union']['clear'] < ex['cells'])
            results.append(info)
    require(len(results) == 8402, 'A2 population')
    stats = {k: {y: summary(z) for y, z in split(v, 'y').items()}
             for k, v in split(results, 'protocol').items()}
    dump(out/'done.json', dict(index=dump(out/'private.json', results),
                               parents=[digest(q/'done.json') for q in (base, geo, bounds, scored)],
                               summary=dump(out/'summary.json', dict(protocol=stats, starts=starts))))


if __name__ == '__main__':
    score(*map(Path, sys.argv[1:]))

"""Summarize all matched contrasts. Average the two directions within each pair."""
from collections import Counter
import json
from math import sqrt
from pathlib import Path
from statistics import median, mean
import sys


def describe(values):
    measured = [x for x in values if x is not None]
    row = dict(n=len(measured), undefined=len(values)-len(measured))
    if measured:
        row.update(low=min(measured), high=max(measured), median=median(measured),
                   mean=mean(measured), positive=sum(x > 0 for x in measured))
    return row


def aggregate(pairs):
    outputs = {}
    for layer in (15, 33):
        for n in (1, 3, 4):
            key = f'B{layer}_{n}'
            block = {}
            for f in 'SPR':
                rows = [p['measures'][key]['natural'] for p in pairs if p['changed'][f]]
                data = {}
                for metric in ('relative', 'projection', 'cosine'):
                    vectors = [[r[f+d][metric] for d in '01'] for r in rows]
                    data[metric] = describe([mean(x) if None not in x else None for x in vectors])
                    data[metric]['both_positive'] = sum(all(y is not None and y > 0 for y in v)
                                                        for v in vectors)
                block[f] = data
            for term in ('SP','SR','PR','SPR'):
                rows = [p['measures'][key]['interactions'][term] for p in pairs
                        if all(p['changed'][f] for f in term)]
                block[term] = {m:describe([r[m] for r in rows]) for m in ('l2','projection')}
            outputs[key] = block
    counts = Counter(k for p in pairs for k,v in p['changed'].items() if v)
    # Post hoc geometrical re-expression of measured distances. No new runs.
    distances = []
    for p in pairs:
        t = p['measures']['B33_1']
        if not p['changed']['P'] or not t['natural_l2']:
            continue
        # Both edges have a common Euclidean length in either orientation.
        values = []
        for d in '01':
            proj = t['natural']['P'+d]['projection']
            length = t['edges']['P_'+d+'0'+d]['l2']
            values.append(sqrt(1 - 2*proj + (length/t['natural_l2'])**2))
        distances.append(values)
    return dict(size=len(pairs), changed=counts, stats=outputs,
                posthoc_distance_ratios=distances)


def main(data):
    pairs = data['pairs']
    if len(pairs) != 8 or [r['group'] for r in pairs] != ['train']*4 + ['dev']*4:
        raise ValueError('pair selection')
    for p in pairs:
        if p['raw'] < 13 or p['pixels'] < p['raw']:
            raise ValueError('suffix')
    return {label: aggregate(rows) for label, rows in [
        ('all', pairs), ('train', pairs[:4]), ('dev', pairs[4:]),
        ('same16', [p for p in pairs if p['raw'] >= 16]),
        ('shorter', [p for p in pairs if p['raw'] < 16]),
        ('same_start', [p for p in pairs if not p['changed']['S']])
    ]}


if __name__ == '__main__':
    print(json.dumps(main(json.loads(Path(sys.argv[1]).read_bytes())),
                     ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2))

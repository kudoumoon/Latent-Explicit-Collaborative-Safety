"""Public checks and exact reproduction of the rounded C8-B exchange table."""
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parent


def load(folder):
    with (folder / 'runs.csv').open() as f:
        receipt, = csv.DictReader(f)
    blob = (folder / 'summary.json').read_bytes()
    if receipt['exit'] != '0' or sha256(blob).hexdigest() != receipt['evidence_sha256']:
        raise ValueError('receipt')
    return json.loads(blob)['cases']


def equal(a, b):
    if not math.isclose(a, b, abs_tol=1e-10, rel_tol=0):
        raise ValueError((a, b))


def verify(c, ref):
    if c['case'] != ref['case'] or c['group'] != ref['group']:
        raise ValueError('order')
    r = c['support_reach']
    decomp = c['decomposition']
    equal(sum(r.values()), decomp['support']['n'])
    equal(c['shared'], r['both'] + decomp['both_other']['n'])
    match = c['match']
    equal(match['matched'] + match['missing'], match['eligible'])
    equal(match['eligible'], sum(r.values()) - r['neither'])
    for j in range(2):
        lo, hi = (row[j] for row in c['base'])
        equal(lo, ref['methods']['joint']['logit'][j])
        equal(hi, ref['methods']['joint']['logit'][j+2])
        for row in decomp.values():
            equal(row['positive'][j] + row['negative'][j], row['net'][j])
        equal(sum(decomp[k]['net'][j] for k in ('support', 'both_other', 'single_other')), hi-lo)
        equal(decomp['all']['net'][j], hi-lo)
        equal(decomp['all']['positive'][j], c['positive_overlap']['totals'][j])
        for label, result in c['swaps'].items():
            if result is None:
                if label == 'support' or match['matched']:
                    raise ValueError('missing exchange')
                continue
            add, drop = result['insert'][j], result['remove'][j]
            equal(lo + add, result['logits'][0][j])
            equal(hi - drop, result['logits'][1][j])
            # Mass exchanged between the two endpoints is conserved.
            equal(math.expm1(add), -math.exp(hi-lo)*math.expm1(-drop))
            for i, logit in enumerate([lo + add, hi - drop]):
                equal(result['probabilities'][i][j], 1/(1+math.exp(-logit)))
                equal(result['alarms'][i][j], int(logit >= 0))
                equal(result['flips'][i][j], int(logit >= 0)-int(c['base'][i][j] >= 0))
            if label == 'support':
                equal(decomp['support']['net'][j], (hi-lo)*math.expm1(add)/math.expm1(hi-lo)
                      if hi != lo else math.expm1(add))
    return c


if __name__ == '__main__':
    print('|四格|交换组|加入 a|加入 b|撤回 a|撤回 b|加入后报警 a、b|撤回后报警 a、b|')
    print('|---|---|---:|---:|---:|---:|---|---|')
    for new, old in zip(load(root), load(root.parent / 'E4_67C8A'), strict=True):
        row = verify(new, old)
        for k, label in [('support', '物证'), ('control', '对照')]:
            x = row['swaps'][k]
            cells = [row['case'], label, *(f'{v:+.6f}' for v in x['insert'] + x['remove']),
                     *[' / '.join(map(str, bits)) for bits in x['alarms']]]
            print('|' + '|'.join(cells) + '|')

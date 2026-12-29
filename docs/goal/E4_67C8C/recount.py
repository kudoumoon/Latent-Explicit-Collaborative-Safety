"""Check public identities and rebuild the C8-C crossing table with standard Python."""
from hashlib import sha256
from pathlib import Path
import csv
import json
import math

root = Path(__file__).resolve().parent


def load(folder):
    with (folder / 'runs.csv').open() as f:
        row, = csv.DictReader(f)
    data = (folder / 'summary.json').read_bytes()
    if row['exit'] != '0' or sha256(data).hexdigest() != row['evidence_sha256']:
        raise ValueError('receipt')
    return json.loads(data)['cases']


def equal(a, b):
    if not math.isclose(a, b, rel_tol=0, abs_tol=1e-10):
        raise ValueError((a, b))


def verify(c, b):
    if c['case'] != b['case'] or c['original'] != b['base'] or c['shared'] != b['shared']:
        raise ValueError('case')
    for method in ('forward', 'reverse'):
        s = c[method]
        (aa, ab), (ba, bb) = s['grid']
        equal(s['interaction'], (aa-ba)-(ab-bb))
        equal(s['contrast'], aa-bb)
        for name, values in [('address', [ab-bb, aa-ba]), ('depth', [ba-bb, aa-ab])]:
            for v, w in zip(values, s[name], strict=True):
                equal(v, w)
            equal(s['mean_'+name], sum(values)/2)
        equal(s['mean_address'] + s['mean_depth'], s['contrast'])
    for s in c['controls'].values():
        equal(s['contrast'], s['change'][0]-s['change'][1])
    for r in range(2):
        lo, hi = (row[r] for row in c['original'])
        rho, end = (row[r] for row in c['mass'])
        equal(c['outside'][r], math.exp(hi-lo)*(1-end))
        equal(c['residual'][r], math.log(rho/end))
        for method in ('forward', 'reverse'):
            equal(c[method]['grid'][r][r] + c['residual'][r], hi-lo)
        for p in range(2):
            for q in range(2):
                value = lo+math.log(rho * math.exp(c['forward']['grid'][p][q])+c['outside'][r])
                equal(value, c['full']['logit'][r][p][q])
                equal(1/(1+math.exp(-value)), c['full']['prob'][r][p][q])
                equal(int(value >= 0), c['full']['alarm'][r][p][q])
        peak = c['peaks'][r]
        if peak is not None:
            added = peak['prior'][r]*math.expm1(peak['local'][r])
            removed = lo + math.log(math.exp(hi-lo)-added)
            equal(peak['removed_logit'], removed)
            equal(peak['removed_prob'], 1/(1+math.exp(-removed)))
            equal(peak['removed_alarm'], int(removed >= 0))
            factor = (hi-lo)/math.expm1(hi-lo) if hi != lo else 1.
            equal(peak['positive_share'], added*factor / b['positive_overlap']['totals'][r])


if __name__ == '__main__':
    print('|四格|参照|aa|ab|ba|bb|初始位置项平均|局部深度项平均|交互|共同域差|')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for cur, old in zip(load(root), load(root.parent/'E4_67C8B'), strict=True):
        verify(cur, old)
        for method, ref in [('forward', '−'), ('reverse', '+')]:
            s = cur[method]
            z = s['grid'][0]+s['grid'][1]+[s['mean_address'], s['mean_depth'],
                                          s['interaction'], s['contrast']]
            print('|'+'|'.join([cur['case'], ref, *(f'{x:+.4f}' for x in z)])+'|')

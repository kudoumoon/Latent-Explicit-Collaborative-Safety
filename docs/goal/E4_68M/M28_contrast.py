"""Offline arithmetic on the signed intervention tables recorded by cross_score."""
import json
from pathlib import Path

import numpy as np

from M27_decomposition import decompose


def main():
    report = json.loads(Path(__file__).with_name('results').joinpath('m68crosseval1.json').read_bytes())
    out = {}
    for k, score in report['risk'].items():
        parts = decompose(score)
        h,a,g,d = parts.T
        reference = report['panels']['all']['methods'][k]['joint']
        if reference['accepted'] != np.flatnonzero(d>0).tolist() or reference['interaction'] != (g>0).sum():
            raise ValueError(k)
        out[k] = dict(nonpositive=int((g<=0).sum()),
                      only_action=int(((g>0)&(g<=abs(a))&(g>abs(h))).sum()),
                      only_history=int(((g>0)&(g<=abs(h))&(g>abs(a))).sum()),
                      both=int(((g>0)&(g<=abs(h))&(g<=abs(a))).sum()),
                      passed=int((d>0).sum()))
    u = 'active_rel_hy'
    v = 'active_cross_hy'
    before,after = [decompose(report['risk'][k]) for k in (u,v)]
    changed = np.flatnonzero((before[:,2]>0)!=(after[:,2]>0))
    return dict(by_method=out, changes=[dict(index=int(j), case=report['crossed'][j],
                before=before[j].tolist(), after=after[j].tolist()) for j in changed],
                columns=['history_offset','movement_offset','interaction','strict_margin'])


if __name__ == '__main__':
    print(json.dumps(main(),indent=2,allow_nan=False))

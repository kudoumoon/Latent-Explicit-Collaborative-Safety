"""M6/M7a. Post-hoc accounting, no model fitting. OUT SEVAL2 CLOCK2."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from .curve_fit import pinned
from .material_fit import CLOCK

EVAL = '92ae759a5418ccd55dd145e9e8c0d316c49479e9ffb43b568519a41f75f87f20'


def count(code, contact, swap, m6, fixed, other):
    i, a, j, b = swap.T
    check(np.array_equal(a, b) and (code[i,a] == 2).all() and (code[j,b] == 0).all(),
          'paired truth')
    reports = {}
    for key, alarm in dict(fixed=fixed, m6=m6, exact_active=fixed | (code >= 2), **other).items():
        pairs = alarm[i,a] & ~alarm[j,b]
        strata = {}
        for name, mask in [('danger',code>0), ('fixed_only',code==1), ('active_only',code==2),
                           ('dual',code==3), ('free',(code==0)&~contact), ('contact',contact)]:
            strata[name] = dict(n=int(mask.sum()), alarms=int((mask & alarm).sum()),
                                gained_vs_m6=int((mask & alarm & ~m6).sum()),
                                lost_vs_m6=int((mask & ~alarm & m6).sum()),
                                original_n=int(mask[:,0].sum()),
                                original_alarms=int((mask[:,0] & alarm[:,0]).sum()))
        reports[key] = dict(by_source=strata, both=int(pairs.sum()),
                            original_both=int(pairs[a==0].sum()))
    return reports


def main(out, score, clock):
    for path, pin, file in [(score,EVAL,'cases.npz'), (clock,CLOCK,'oracle.npz')]:
        check(pinned(out, path) == pin and digest(path/file) ==
              json.loads((path/'done.json').read_bytes())['files'][file], 'frozen input')
    with np.load(score/'cases.npz') as d, np.load(clock/'oracle.npz') as t:
        fixed = d['curve_mean_fixed_prob'] >= .5
        total = d['curve_mean_alarm']
        check(np.array_equal(total, d['curve_mean_risk'] >= .5) and not (fixed & ~total).any(),
              'alarm accounting')
        check(t['centres_seen'].all(), 'all centres required for this accounting')
        other = {}
        raw = {}
        for mode in ('static','quarter','mirror','rigid','backward','segment_async','rigid_async'):
            support = t['centres_'+mode] < -.001
            other[mode] = fixed | support
            raw[mode] = int((support[:,0] & (d['code'][:,0] == 0)).sum())
        reports = count(d['code'], d['contact'], d['swap'], total, fixed, other)
        i, a, j, b = d['swap'].T
        blocked = int(fixed[j,b].sum())
    seal(out, evaluation=EVAL, clock=CLOCK, script=digest(Path(__file__)), reports=reports,
         forced_legal_alarms=blocked, original_legal_active_alarms=raw,
         scope='Post hoc F3 development. Aggregate alarm counts, not decisions. '
         'Only m6 and fixed use predictions alone. Other rows use privileged labels or motion. '
         'Replacing the active conditional changes the meaning of alerts on fixed-only cases.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

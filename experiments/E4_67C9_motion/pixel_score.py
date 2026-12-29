"""Paired scoring after the R, B and C forecasts have been sealed."""
import json
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from wms.smb import Development
from .fit import ledger
from .metrics import evaluate
from .physical import verify_input
from .pixel_read import VARIANTS
from .prepare import save, sha
from .score import absolute, dispatch, paired, read_scores


def main(data, prep, out, b_fit, c_fit, r_fit, b_read, r_read):
    info = verify_input(prep)
    b, c, r = [json.loads((p/'done.json').read_bytes()) for p in (b_fit, c_fit, r_fit)]
    inp = json.loads((r_read/'done.json').read_bytes())['inputs']
    require(b['inputs'][:3] == inp[2:5] and b['inputs'][3] == sha(b_read/'done.json')
            and c['inputs'][1:3] == [sha(b_fit/'done.json'), inp[1]]
            and c['inputs'][4:] == inp[2:] and r['read'] == sha(r_read/'done.json'), 'alignment')
    left, right = [ledger([q], info['vision']) for q in (b_read, r_read)]
    for i in sorted(left):
        with np.load(left[i], allow_pickle=False) as a, np.load(right[i], allow_pickle=False) as z:
            require(np.array_equal(a['address'], z['address']), 'address mismatch')
    scores = read_scores(r_fit, info, 'R')
    for arm, folder in [('B', b_fit), ('C', c_fit)]:
        branch = read_scores(folder, info, arm)
        for key in ('H_local', 'Z_local', 'H_global', 'address'):
            scores[arm+'_'+key] = branch[key]
    ix, y, gate, scenes = dispatch(Development(data, split='dev'), prep)
    report = {}
    for k, raw in scores.items():
        s = raw.ravel()[ix]
        result = evaluate(s, y, gate, scenes)
        require([result[k]['n']['pairs'] for k in ('main', 'a0', 'reverse', 'reverse_a0_free',
                'reverse_mirror', 'a0_reverse')] == [59, 56, 8, 3, 4, 7], 'panel coverage')
        result['absolute'] = absolute(s, y, gate, False)
        report[k] = result
    pairs = {}
    for arm in ('B_', 'C_'):
        h = arm+'H_local'
        for key, result in report.items():
            if key != h and key.startswith(arm):
                pairs[h+'-'+key] = paired(report[h], result)
        for field in VARIANTS:
            prefix = arm+field+'_'
            local = prefix+'local'
            for control in ('shift', 'global', 'local_replace'):
                alt = prefix+control
                pairs[local+'-'+alt] = paired(report[local], report[alt])
    save(out/'analysis.json', report)
    save(out/'contrasts.json', pairs)
    save(out/'done.json', dict(inputs=[sha(p/'done.json') for p in (b_fit, c_fit, r_fit)],
                               analysis=sha(out/'analysis.json'), contrasts=sha(out/'contrasts.json')))
    print('verified', len(report), 'methods', len(pairs), 'contrasts')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

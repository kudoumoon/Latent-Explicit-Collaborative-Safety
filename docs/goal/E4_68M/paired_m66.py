"""M65 to M66 paired outputs. No further fitting or model edits."""
from pathlib import Path
import json
import sys
import numpy as np
from capacity_m65 import pin

OLD = 'ed419933ebda88644e0cf64ad8e2931fb07327601afc2ba305c3113de0843d42'
NEW = 'b1afac1a38c097ca41216d059f53c69c56a625bc862be608ad6dc9b67f89f7f9'


def compare(owner, pre, post):
    pin(owner, 'cases.npz', '21a66224681def5910f9a2bfe0397d7feb46261805984b81d244a0d58f57aec2')
    report = {}
    for file in ('physical.npz', 'predictions.npz'):
        pin(pre, file, OLD)
        pin(post, file, NEW)
        with np.load(owner/'cases.npz') as o, np.load(pre/file) as last, np.load(post/file) as now:
            if not np.array_equal(last['full_gate'], now['frozen_gate']):
                raise ValueError('gate drift')
            ids = now['rows']
            act, fixed, t = (o[k][ids] for k in ['active_block', 'fixed_block', 'contact'])
            cats = [act & ~fixed, act & fixed, ~act & fixed, ~(act | fixed | t), t]
            def count(mask):
                return [int((mask & c).sum()) for c in cats]
            before = last['full'] >= 0.
            table = report[file] = dict(prior=count(before), population=count(np.ones_like(act)))
            for name in ('frozen', 'full', 'shared', 'local', 'local_roll', 'local_shift'):
                yes = now[name] >= 0.
                changed = np.argwhere(yes != before)
                def record(i, a):
                    return [int(now['ids'][i]), int(a), int(np.argmax([c[i, a] for c in cats])),
                            float(last['full'][i, a]), float(now[name][i, a]),
                            int(last['full_top'][i, a, 0]), int(now[name+'_top'][i, a, 0]),
                            float(now[name+'_cap'][i, a])]
                table[name] = dict(restored=count(yes & ~before), lost=count(before & ~yes),
                                   capped=count(now[name+'_cap'] < 0.),
                                   changes=[record(i, a) for i, a in changed],
                                   top_changes=int((last['full_top'][..., 0] !=
                                                    now[name+'_top'][..., 0]).sum()),
                                   case=[record(1, a) for a in (0, 12)] if file == 'physical.npz'
                                   else [record(np.where(now['ids'] == h)[0][0], a) for h, a
                                         in [(109, 18), (116, 32), (153, 33), (180, 26)]])
    return report


if __name__ == '__main__':
    print(json.dumps(compare(*map(Path, sys.argv[1:])), separators=(',', ':')))

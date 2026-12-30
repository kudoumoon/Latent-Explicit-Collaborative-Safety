"""Score only. Join frozen outputs after I8. No new ranking, threshold or action."""
import json
from pathlib import Path
import sys

import numpy as np
from experiments.E4_68F_relations import relook as f
from experiments.E4_68F_relations.score import labels, top_four
from experiments.E4_68G_relations.feedback import digest, seal
from experiments.E4_68G_relations.surface_risk import G4, TARGETS
from experiments.E4_68I_convergence.trace import roster

PIN = 'ebec76c4b7c662f7bad1b872f09f90824a309ee12c69f951b552880cf9f8bf80'


def main(out, transfer, judge, target, mapped):
    f.check(digest(transfer/'done.json') == PIN and digest(target) == TARGETS and
            digest(mapped/'learned.npz') == G4, 'seal')
    report = json.loads((transfer/'done.json').read_bytes())
    f.check(digest(transfer/'arms.npz') == report['predictions'], 'transfer')
    with np.load(transfer/'arms.npz') as bank:
        final = bank['measured_sphere']
        f.check(np.array_equal(final, bank['measured_pair']), 'two-frame control')
    with np.load(mapped/'learned.npz') as g:
        proposed = top_four(g['site'])
        risk, without = g['risk'], g['without']
    with np.load(target) as data:
        scored = labels(data)
    y, contact, kind = (scored[k] for k in ('y', 'contact', 'kind'))
    mask, col = roster(judge)
    f.check(all(np.array_equal(a, col(k)) for k, a in
                [('g4', risk), ('kind', kind), ('contact', contact), ('y', y)]), 'alignment')
    bits = scored['proxy'].reshape(39, 34, -1)
    hit = np.take_along_axis(bits, proposed, 2)
    varying = y & ~y.reshape(13, 3, -1).all(1).repeat(3, 0)
    a, b, c = risk >= .5, without >= .5, col('measured') >= .5
    orig = np.broadcast_to(np.arange(34) == 0, y.shape)
    flags = dict(danger=y, dynamic=varying, direct=kind > 0, active=kind == 1, fixed=kind == 2,
                 available=bits.any(2), hit1=hit[..., 0], hit4=hit.any(2),
                 synced=(scored['aux'] == 1).any(2), center=col('center') > 0,
                 purchased=col('hit') > 0, original=orig, focus=mask,
                 g4=a, no_event=b, measured=c, final=final, positive_flip=a & ~b,
                 negative_flip=b & ~a, event_raises=risk > without)
    groups = dict(all_danger=y, legal=~y, contact=contact, original_danger=orig & y,
                  original_legal=orig & ~y, original_miss=orig & y & ~final,
                  overlap=mask, rescued=y & ~c & final, residual=y & ~final,
                  outside_overlap=y & ~final & ~mask, stable_other=y & ~final & ~mask & ~varying,
                  dynamic_miss=varying & ~final, direct_alarm=y & (kind > 0) & final,
                  direct_miss=y & (kind > 0) & ~final,
                  located=y & hit.any(2), located_miss=y & hit.any(2) & ~final)
    groups.update({'parent_'+str(g): y & ~final & (np.arange(39)[:, None]//3 == g)
                   for g in range(13)})
    result = {name: dict(n=int(group.sum()), **{k: int((group & v).sum())
                                               for k, v in flags.items()})
              for name, group in groups.items()}
    f.csv_write(out/'ledger.csv', [dict(h=h, a=d, **{k: int(v[h, d]) for k, v in flags.items()},
                                         risk=float(risk[h, d]), without=float(without[h, d]))
                                    for h, d in np.ndindex(y.shape)])
    seal(out, target=TARGETS, g4=G4, transfer=PIN, cohorts=result,
         file=digest(out/'ledger.csv'), scope='Scoring only, overlapping subgroups. '
             'Without deletes local event readout but retains correspondence mass.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

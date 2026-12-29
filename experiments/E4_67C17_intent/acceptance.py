"""Check actual one-command research calls against frozen outputs. No scoring data."""
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import dump
from . import feedback as fb, mechanism as m, reader, replay, support


def run(out, root, work):
    f = replay.load(reader.folder(work, 'F'), support.PARENT, 'requests')
    g = replay.load(reader.folder(work, 'G'), reader.G, 'requests')
    report, raw = {}, {}
    for name in ('A', 'C', 'D'):
        model = reader.Controlled(work, root, name)
        n = len(model.x['base'])
        scores = np.empty((n, 2, 3))
        chosen = np.empty_like(scores, int)
        maintenance_checks = 0
        for i, s, j in np.ndindex(n, 2, 3):
            z = model.read(i, s, fb.LENGTH[j])
            scores[i, s, j], chosen[i, s, j] = z.risk, z.tile
            for k in ('tile', 'request', 'alert', 'conflict', 'retain'):
                require(getattr(z, k) == f[name+'_'+k][i, s, j], name+' '+k)
            if name == 'D':
                require(z.requires_new_observation and z.maintenance_candidate is None
                        and not z.maintenance_request,
                        'refresh inaccessible')
                continue
            x = model.x
            ids = x['ids'][i, s]
            idx = i, s, j
            prefix = name+'_policy_H_'
            require(z.maintenance_candidate == ids[f[prefix+'rank'][idx]]
                    and z.maintenance_request == f[prefix+'request'][idx], 'F policy')
            tile = support.propose(z, x['base'][idx], x['old'][i, s, :, -1], ids)
            wanted = g[name+'_H_request'][idx]
            require(tile == (int(ids[g[name+'_H_rank'][idx]]) if wanted else None), 'G policy')
            maintenance_checks += 1
        err = float(np.max(abs(scores-f[name+'_risk'])))
        require(err <= 1e-10, 'score regression')
        report[name] = dict(actions=scores.size, error=err, maintained=maintenance_checks,
                            pending_new=int(f[name+'_request'].sum()) if name == 'D' else 0,
                            maintenance_checked=scores.size)
        raw[name+'_risk'], raw[name+'_address'] = scores, chosen
    model = reader.Dynamic(work)
    logits = np.empty((90, 34))
    addresses = np.empty((90, 34, 4), int)
    for i in range(90):
        data = model.history(i)
        for j in range(34):
            logits[i, j], addresses[i, j] = model.one(data, j)
    raw['E_logit'], raw['E_address'] = logits, addresses
    pin = m.d.seal(out/'private.npz', raw)
    bank = replay.load(reader.folder(work, 'E'), reader.E1, 'private',
                       ('logit__H', 'source__H', 'ids'))
    err = float(abs(logits-bank['logit__H']).max())
    order = np.argsort(-bank['source__H'], axis=-1, kind='stable')[..., :4]
    require(err <= 1e-10 and np.array_equal(logits >= 0., bank['logit__H'] >= 0.)
            and np.array_equal(addresses, np.take_along_axis(bank['ids'][:, None], order, -1)),
            'E single candidate')
    report['E'] = dict(actions=int(logits.size), addresses=int(addresses.size), logit_error=err)
    dump(out/'done.json', dict(private=pin, parents=dict(**m.RECEIPTS, E=reader.E1,
                               F=support.PARENT, G=reader.G), summary=dump(out/'summary.json', report)))


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))

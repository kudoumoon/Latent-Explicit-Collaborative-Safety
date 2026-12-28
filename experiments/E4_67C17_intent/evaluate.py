"""Locked metrics for C17-A. never fit on simulated outcomes."""
import numpy as np
from wms.safemove import require
from experiments.E4_67C16_value import controlled as d
from . import feedback as fb
from .intent import FOLD


def signs(diff):
    return dict(n=int(diff.size), win=int((diff > 0).sum()), tie=int((diff == 0).sum()),
                loss=int((diff < 0).sum()))


def pairs(risk, danger):
    side = np.diff(danger.astype(int), axis=1)
    delta = np.diff(risk, axis=1)*side
    rank = [signs(delta[..., j][side[..., j] != 0]) for j in range(3)]
    dy = danger.reshape(24, 7, 2, 3).astype(int)
    dr = risk.reshape(dy.shape)
    changes = dy[:, 1:]-dy[:, :1]
    move = changes*(dr[:, 1:]-dr[:, :1])
    event = [signs(move[..., j][changes[..., j] != 0]) for j in range(3)]
    # On two histories require a reversal at identical length; test both axes.
    tables = {}
    for op, u, j, which in [('remove', 1, 2, np.arange(24)),
                            ('move', 5, 1, np.flatnonzero(np.arange(24)//4 % 2))]:
        y = dy[which, u:u+2, :, j]
        r = dr[which, u:u+2, :, j]
        require((y == y[0]).all() and np.all(y.sum(1) == 1) and np.all(y.sum(2) == 1),
                'reversal labels')
        z = (np.diff(y, axis=2)*np.diff(r, axis=2)).squeeze(-1)
        h = (np.diff(y, axis=1)*np.diff(r, axis=1)).squeeze(1)
        tables[op] = dict(n=len(which), both=int((z > 0).all(1).sum()),
                          one=int(((z > 0).sum(1) == 1).sum()), tie=int((z == 0).any(1).sum()),
                          reversed=int((z < 0).any(1).sum()), history_both=int((h > 0).all(1).sum()),
                          full=int(((z > 0).all(1) & (h > 0).all(1)).sum()),
                          same_action_margin=h.tolist())
    return dict(side=rank, event=event, reversal=tables)


def quality(risk, truth):
    hit = truth == 'PENETRATION'
    alert = risk >= .5
    return dict(n=int(hit.size), danger=int(hit.sum()), brier=float(((risk-hit)**2).mean()),
                miss=int((hit & ~alert).sum()), false_free=int(((truth == 'FREE') & alert).sum()),
                false_contact=int(((truth == 'CONTACT') & alert).sum()))


def curve(priority, fixed):
    """Expected cumulative count under a uniform order within every exact tie."""
    require(priority.shape == fixed.shape and np.isfinite(priority).all(), 'budget')
    _, idx, n = np.unique(priority, return_inverse=True, return_counts=True)
    rates = np.bincount(idx.ravel(), weights=fixed)/n
    return np.r_[0., np.cumsum(np.repeat(rates[::-1], n[::-1]))]


def summarize(a, r, q, single, multi, truth, event, witness):
    base = a['base']
    passed, danger = base == 'PASS', truth == 'PENETRATION'
    missed = passed & danger
    require(danger.sum((0, 1)).tolist() == [0, 108, 288] and missed.sum() == 28
            and (np.unique(event.reshape(24, 7), axis=0) ==
                 ['static', 'remove0', 'remove1', 'color0', 'color1', 'move0', 'move1']).all(),
            'C5 outcomes or event order')
    confirm = witness.any(2)
    res = dict(V3=d.counts(truth, base, base), P_by_length=danger.sum((0, 1)).tolist(),
               V3_binary=quality((base == 'REJECT').astype(float), truth),
               bank_hits=int((confirm & danger).sum()), bank_wrong=int((confirm & ~danger).sum()))
    frozen = {}
    solo = {}
    for name, s in r.items():
        risk, alert = s['risk'], s['alert']
        hit = single[name]
        row = dict(quality=quality(risk, truth), pairs=pairs(risk, danger),
                   physical_top=int((hit & danger).sum()), unalerted_top=int((hit & danger & ~alert).sum()),
                   missed_pass_top=int((missed & hit).sum()), missed_alert=int((missed & alert).sum()),
                   top_error=int((hit & ~danger).sum()),
                   family=[quality(risk[FOLD == i], truth[FOLD == i]) for i in range(6)],
                   lengths=[quality(risk[..., j], truth[..., j]) for j in range(3)],
                   changed_from_E=int((s['rank'] != r['E']['rank']).sum()),
                   gained_top=int((danger & hit & ~single['E']).sum()),
                   lost_top=int((danger & single['E'] & ~hit).sum()))
        for tag, request in [('risk_only', passed & alert), ('old_only', s['conflict']),
                             ('joint', s['request'])]:
            v = fb.certify(base, request, hit, np.ones_like(hit))
            row[tag] = dict(queries=int(request.sum()), **d.counts(truth, base, v))
            frozen[name+'_'+tag] = v
        solo[name] = row
    anchor = passed & (a['old'][:, :, 4] > 0)
    final = fb.certify(base, anchor, witness[:, :, 4], np.ones_like(passed))
    res['direct'] = dict(queries=int(anchor.sum()), **d.counts(truth, base, final))
    batch = {}
    for k, hit in multi.items():
        v = fb.certify(base, np.ones_like(hit), hit, np.ones_like(hit))
        fixed = (hit & missed).sum((1, 2))
        curves = np.stack([curve(q[k][FOLD == j, 2], fixed[FOLD == j]) for j in range(6)])
        batch[k] = dict(queries=d.N, **d.counts(truth, base, v),
                        by_family=curves[:, -1].round().astype(int).tolist(),
                        expected_fixed=curves.sum(0).round(7).tolist(),
                        address_diff_H=int((q[k][:, :2] != q['H'][:, :2]).any(1).sum()),
                        extra_H=int((missed & multi['H'] & ~hit).sum()),
                        lost_H=int((missed & hit & ~multi['H']).sum()))
        frozen['batch_'+k] = v
    require(batch['C16_RGB']['fixed'] == 28, 'F original review')
    main = r['H']
    examples = {}
    for k, mask in [('unwarned_saved', missed & single['H'] & main['request'] & ~main['alert']),
                    ('saved', missed & single['H'] & main['request']),
                    ('remaining', missed & ~(single['H'] & main['request'])),
                    ('contact_alert', (truth == 'CONTACT') & main['alert']),
                    ('failed_top', danger & ~single['H'])]:
        examples[k] = None
        if mask.any():
            i, s, j = map(int, np.argwhere(mask)[0])
            b = main['rank'][i, s, j]
            examples[k] = dict(history=i, side=s, length=fb.LENGTH[j], event=str(event[i]),
                               tile=int(a['ids'][i, s, b]), risk=float(main['risk'][i, s, j]),
                               request=bool(main['request'][i, s, j]), truth=str(truth[i, s, j]),
                               before=str(base[i, s, j]), after=str(frozen['H_joint'][i, s, j]))
    return dict(**res, single=solo, batch=batch, examples=examples), frozen

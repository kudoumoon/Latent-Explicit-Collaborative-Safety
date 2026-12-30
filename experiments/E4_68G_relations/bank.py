"""Offline G6 access and retention ablations. No new purchases or action decisions.

python -B -m experiments.E4_68G_relations.bank OUT TARGETS REPLIES PRIOR PRED POSTRUN
"""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations import relook as f, retain
from .feedback import SHAPE, digest, seal
from .posterior import METHODS, outcomes, private_csv
from .switches import PRIOR, REPLIES, TARGETS, paid_arrays
from .tickets import POST, confirm


SOURCES = ('source', 'static', 'sync')
POLICIES = ('four', 'first', 'recent', 'replies', 'relation', 'joint', 'gap_replies', 'gap_joint')


def gather(grid, address):
    """History, action, patch -> history, purchase rank, action."""
    return np.take_along_axis(grid, address[:, None], axis=2).transpose(0, 2, 1)


def plans(book, point):
    """Use only purchased responses and the same early relation scores for all arms."""
    support = gather(point, book['address'])
    hit, refute = book['code'] % 2 == 1, book['code'] >= 2
    keep = {k: np.zeros(book['address'].shape, bool) for k in POLICIES}
    keep['four'][:] = True
    for h in range(len(hit)):
        pairs = retain.select(support[h], hit[h], refute[h])
        # Only suppress redundant projected conflict. A local refutation remains local.
        new = retain.select(support[h], hit[h] & ~book['center'][h], refute[h])
        pairs.update(gap_replies=new['replies'], gap_joint=new['joint'])
        for key, pair in pairs.items():
            keep[key][h, list(pair)] = True
    for key, mask in keep.items():
        f.check((mask.sum(1) == (4 if key == 'four' else 2)).all(), 'retention size')
    return keep


def access(book, mask, mode):
    """Restrict access after retention. Never pivot to a different ticket."""
    use = book['use']
    f.check(mode in ('trigger', 'shared') and (use.sum(1) == 1).all(), 'access or quota')
    own = book['trigger'][:, :, None] == np.arange(use.shape[2])
    rights = own if mode == 'trigger' else np.ones_like(use)
    allowed = rights & mask[:, :, None]
    return rights, allowed, (use & allowed).any(1)


def risk(prob, base, y, contact):
    """Changes are after minus before. Each parent contains three complete histories."""
    result = outcomes(prob, base, y, contact)
    for label, legal in (('free', ~y & ~contact), ('contact', contact)):
        result['new_false_'+label] = int((legal & (prob >= .5) & (base < .5)).sum())
        result['cleared_false_'+label] = int((legal & (prob < .5) & (base >= .5)).sum())
    result['parent_brier_change'] = ((prob-y)**2-(base-y)**2).reshape(len(y)//3, -1).mean(1).tolist()
    return result


def evidence(book, tables, y, rights, allowed):
    """Availability of any witnessed point and the actual designated ticket are distinct."""
    center = book['center'][:, 0]
    hit = (allowed & (book['code'] % 2 == 1)).any(1)
    refuted = (allowed & (book['code'] >= 2)).any(1)
    own = book['trigger'][:, :, None] == np.arange(y.shape[1])
    fields = dict(projected=hit, projected_added=hit & ~center, refuted=refuted,
                  gap=(allowed & book['gap']).any(1), unhinted_block=y & ~center & ~hit,
                  refuted_block=y & refuted, refuted_with_current=refuted & hit)
    for name in SOURCES:
        table = tables[name]
        prior = table['center'].any(2) & y
        eligible = table['noncenter'].any(2) & y
        paid = gather(table['noncenter'], book['address']) & y[:, None, :]
        before = (paid & rights).any(1)
        found = (paid & allowed).any(1)
        details = dict(center=prior, eligible=eligible, eligible_new=eligible & ~prior,
                       hit=found, added=found & ~prior, lost=before & ~found,
                       last_lost=before & ~found & ~prior,
                       reuse_only=found & ~(paid & allowed & own).any(1),
                       designated=(paid & allowed & book['use']).any(1))
        fields.update({name+'_'+k: v for k, v in details.items()})
    fields['refuted_with_sync'] = refuted & fields['sync_hit']
    return fields


def contrast(after, before, y, contact):
    """Paired changes under identical purchases and candidate denominators."""
    prob, flags = after
    ref, old = before
    result = dict(risk=risk(prob, ref, y, contact))
    for key in ('used', 'projected_added', 'refuted', *(s+'_added' for s in SOURCES)):
        gain, loss = flags[key] & ~old[key], old[key] & ~flags[key]
        delta = gain.astype(int)-loss
        result[key] = dict(gain=int(gain.sum()), loss=int(loss.sum()),
                           by_parent=delta.reshape(len(y)//3, -1).sum(1).tolist())
    return result


def score(method, book, keep, p, post, y, contact, tables):
    """Each row is one candidate under one access rule. No reallocation on deletion."""
    report, states, rows = {}, {}, []
    hidx, didx = np.indices(p.shape)
    rank = book['use'].argmax(1)
    patch = book['address'][hidx, rank]
    trigger = book['trigger'][hidx, rank]
    for policy, mask in keep.items():
        report[policy] = {}
        for mode in ('trigger', 'shared'):
            rights, allowed, used = access(book, mask, mode)
            prob = np.where(used, post, p)
            fields = evidence(book, tables, y, rights, allowed)
            fields.update(used=used, evicted=~mask[hidx, rank],
                          withheld=mask[hidx, rank] & ~used, changed=prob != p)
            states[policy, mode] = prob, fields
            info = dict(risk=risk(prob, p, y, contact))
            for name, subset in (('all', np.ones_like(y)), ('BLOCK', y), ('FREE', ~y & ~contact),
                                 ('CONTACT', contact), ('low_block', y & (p < .5))):
                info[name] = dict(n=int(subset.sum()),
                                  **{k: int(v[subset].sum()) for k, v in fields.items()})
            report[policy][mode] = info
            for h, d in np.ndindex(p.shape):
                rows.append(dict(method=method, policy=policy, access=mode, h=h, d=d,
                                 rank=int(rank[h, d]+1), patch=int(patch[h, d]),
                                 trigger=int(trigger[h, d]), prior=float(p[h, d]),
                                 risk=float(prob[h, d]), low=int(p[h, d] < .5),
                                 block=int(y[h, d]), contact=int(contact[h, d]),
                                 **{k: int(v[h, d]) for k, v in fields.items()}))
    for (policy, mode), state in states.items():
        cell = report[policy][mode]
        if mode == 'shared':
            cell['vs_trigger'] = contrast(state, states[policy, 'trigger'], y, contact)
        if policy != 'four':
            cell['vs_four'] = contrast(state, states['four', mode], y, contact)
        if policy.startswith('gap_'):
            cell['vs_unmasked'] = contrast(state, states[policy[4:], mode], y, contact)
    return report, rows


def check_g6(report, original):
    """The unpruned shared arm must recover the sealed G6 risk and coverage."""
    four = report['four']
    base = original['one_of_four']['updates']['posterior']
    for key, value in base.items():
        if key != 'parents':
            f.check(np.isclose(four['shared']['risk'][key], value, atol=1.e-12, rtol=0.),
                    'G6 outcome disagreement')
    for name in SOURCES:
        for mode in ('trigger', 'shared'):
            f.check(four[mode]['BLOCK'][name+'_hit'] == original['coverage']['BLOCK'][name+'_'+mode],
                    'G6 evidence disagreement')


def main(out, targets, replies, prior, prediction, run):
    arm = prediction.stem
    receipt = json.loads((run/'done.json').read_bytes())
    f.check(arm in POST and digest(run/'done.json') == POST[arm]
            and digest(prior) == PRIOR and digest(prediction) == receipt['predictions']
            and digest(replies) == receipt['replies'] == REPLIES
            and digest(targets) == receipt['targets'] == TARGETS, 'input identity')
    with np.load(prior, allow_pickle=False) as base, np.load(prediction, allow_pickle=False) as pred:
        p, like = pred['risk'].astype(float), pred['like'].astype(float)
        point = base['point'].reshape(SHAPE).astype(float)
        f.check(np.array_equal(p, base['risk']) and np.isfinite(point).all(), 'early prior')
        point = np.exp(-np.logaddexp(0., -point))
    # The offline response map is used only to authenticate the purchased observations.
    with np.load(replies, allow_pickle=False) as bank:
        code = bank['hit'].astype(np.uint8)+2*bank['refute'].astype(np.uint8)
        center, gap = bank['center'], bank['gap']
    records, books = confirm(run, receipt, arm, p, like, code, gap)
    saved, keep, post = [], {}, {}
    for method, book in books.items():
        f.check((book['center'] == center[:, None, :]).all(), 'center disagreement')
        keep[method] = plans(book, point)
        for policy, mask in keep[method].items():
            for h in range(len(p)):
                saved.append(dict(method=method, policy=policy, h=h,
                                  patches=' '.join(map(str, book['address'][h, mask[h]]))))
        chosen = [r for r in records if r['method'] == method and r['stage'] == 'one_of_four']
        post[method] = paid_arrays(chosen, p, like, code)[-1]
    out.mkdir(parents=True, exist_ok=True)
    private_csv(out/'kept.csv', saved)
    with np.load(targets, allow_pickle=False) as truth:
        y, contact = truth['y'], truth['contact']
        f.check(y.shape == contact.shape == p.shape and y.dtype == contact.dtype == bool
                and y.sum() == 345 and contact.sum() == 4 and not (contact & y).any(), 'roster')
        tables = f.annotations(truth)
    results, rows = {}, []
    for method in METHODS:
        results[method], detail = score(method, books[method], keep[method], p, post[method],
                                        y, contact, tables)
        rows.extend(detail)
        check_g6(results[method], receipt['methods'][method])
    private_csv(out/'actions.csv', rows)
    seal(out, arm=arm, targets=TARGETS, replies=REPLIES, prior=PRIOR, purchase=POST[arm],
         predictions=receipt['predictions'], per_method=receipt['per_method'], methods=results,
         files={k: digest(out/k) for k in ('actions.csv', 'kept.csv')},
         scope='F3 train post-hoc G6 access and terminal retention only. No new reads or permission.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

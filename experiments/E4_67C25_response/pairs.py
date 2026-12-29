"""C25 CF development evaluation. All predictions precede access to offline witnesses."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

from experiments.E4_67C9_motion import metrics as c9
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C13_applicability import scoring
from experiments.E4_67C16_value import decision, score as c16
from experiments.E4_67C17_intent import natural
from experiments.E4_67C21_review import implicit
from experiments.E4_67C22_segment.split import check, read
from experiments.E4_67C24_reader import score as c24
from wms.safemove import require

C24 = '49b81599d272ddc28d0c286b4c71914550b763544b772c12d7ab51bbbbb44959'
MODES = ('early', 'late', 'geo', 'roll', 'off', 'static')
READERS = (*MODES, 'C24')
RISKS = (*READERS, 'G')
PANELS = ('within', 'across', 'main', 'reverse')
K = 4


def validate(x, old):
    shape = (90, 34)
    require(x['actions'].shape == (*shape, 3) and x['ids'].shape == (90, 144)
            and all(np.array_equal(x[k], old[k]) for k in ('actions', 'ids')),
            'registered movements and address order')
    for key in (*('risk__'+k for k in MODES), 'after__early'):
        require(x[key].shape == shape and x[key].dtype.kind == 'f'
                and np.isfinite(x[key]).all(), 'invalid logits '+key)
    for k in MODES:
        a = x['idx__'+k]
        require(a.shape == (*shape, K) and a.dtype.kind in 'iu'
                and (a >= 0).all() and (a < 144).all()
                and (np.diff(np.sort(a, axis=-1), axis=-1) > 0).all(), 'invalid addresses '+k)
    require(np.array_equal(x['risk__static'], x['risk__early'])
            and np.array_equal(x['idx__static'][..., 0], x['idx__early'][..., 0]),
            'static may change only subsequent addresses')
    require((x['after__early'] <= x['risk__early']).all(), 'first miss increased danger logit')


def load(previous, folder, pin):
    receipt = check(folder, pin)
    fields = ('actions', 'ids', 'after__early', *('risk__'+k for k in MODES),
              *('idx__'+k for k in MODES))
    x = read(folder, 'predictions', receipt['predictions'], fields)
    a = check(previous, C24)
    old = read(previous, 'predictions', a['predictions'], ('actions', 'ids', 'risk__H', 'idx__H'))
    validate(x, old)
    # C24's receipt binds summary.json, which in turn binds the private outcome archive.
    meta = json.loads(natural._checked(previous/'summary.json', a['summary']))['artifacts']
    fields = (*old, 'label', 'proof', 'group', 'scene', 'v3', 'prior__risk__G',
              'query__dual_geo', 'queue__H', 'hit__H', 'data__ix', 'data__gate', 'data__y',
              'data__scene', *('row__'+k for k in PANELS))
    raw = read(previous, 'private', meta['private'], fields)
    require(all(np.array_equal(raw[k], v) for k, v in old.items()), 'C24 prediction replay')
    for prefix in ('risk', 'idx', 'queue', 'hit'):
        raw[prefix+'__C24'] = raw.pop(prefix+'__H')
    raw['risk__G'] = raw.pop('prior__risk__G')
    raw['hit__dual_geo'] = raw.pop('query__dual_geo')
    raw.update(x)
    return raw, dict(C24=C24, C24_private=meta['private'], C24_predictions=a['predictions'],
                     C25=pin, predictions=receipt['predictions'])


def stable_rows(ix, y, gate, main):
    """Same action in sibling histories. Only the binary outcome is known unchanged."""
    left, right = c9.PAIRS.T
    # b may be shared by many different changing actions a and orientations.
    result = dict(matched_free=np.unique(np.sort(main[:, 2:], axis=1), axis=0))
    for name, value in [('all_free', 0), ('all_block', 1)]:
        ok = gate & (y == value) & (np.arange(34) >= 2)
        g, p, a = np.nonzero(ok[:, left] & ok[:, right])
        result[name] = np.column_stack([ix[g, left[p], a], ix[g, right[p], a]])
    return result


def panels(raw):
    ix, y, gate = (raw['data__'+k] for k in ('ix', 'y', 'gate'))
    implicit.roster(ix, raw['actions'])
    rows, _ = scoring.panels(ix, y, gate)
    g, _, i, j, a, b = next(r for k, r, _ in c9._rectangles(y, gate) if k == 'reverse')
    rows['reverse'] = np.column_stack([ix[g, i, a], ix[g, j, a], ix[g, i, b], ix[g, j, b]])
    require(len(g) == 13 and all(np.array_equal(raw['row__'+k], v) for k, v in rows.items()),
            'C24 pairs and rectangles')
    stable = stable_rows(ix, y, gate, rows['main'])
    for name, r in stable.items():
        require((raw['label'].ravel()[r] == ('BLOCK' if name == 'all_block' else 'FREE')).all()
                and (r[:, 0] % 34 == r[:, 1] % 34).all(), 'stable outcome alignment')
        raw['row__'+name] = r
    return rows, stable, scoring.levels(ix, raw['data__scene'], {**rows, **stable})


def flags(name, scores, hits=None):
    """Order is the historical C24 definition. Strict requires both axes on rectangles."""
    if name in ('within', 'across'):
        correct = scores[:, 0]-scores[:, 1] > c9.TOL
        target = [True, False]
        strict = correct
    else:
        ai, aj, bi, bj = scores.T
        target = [True, False, False, name == 'reverse']
        if name == 'main':
            correct = ai-aj > abs(bi-bj)+c9.TOL
            strict = correct & (ai-bi > c9.TOL)
        else:
            require(name == 'reverse', 'unknown panel')
            correct = (ai-bi > c9.TOL) & (bj-aj > c9.TOL)
            strict = correct & (ai-aj > c9.TOL) & (bj-bi > c9.TOL)
    absolute = ((scores >= 0) == target).all(1)
    result = dict(ordered=correct, strict=strict, absolute=absolute)
    if hits is not None:
        found = hits[:, target].all(1)
        result.update(proof=found, joint=correct & found, strict_joint=strict & found,
                      absolute_joint=absolute & found)
    return result


def summary(events, unit, scene):
    """Give equal weight to each history (or pair), then group, then scene."""
    answer = {}
    for name, values in events.items():
        counts = {k: int(v.sum()) for k, v in values.items() if v.dtype == bool}
        _, rates = scoring.by_scene(list(values.values()), unit, scene)
        avg = dict(zip(values, rates.mean(0).tolist(), strict=True))
        record = dict(**counts, macro=avg,
                      mean={k: float(v.mean()) for k, v in values.items() if v.dtype != bool})
        if name != 'early':
            change = {}
            for key, v in values.items():
                ref = events['early'][key]
                _, by_scene = scoring.by_scene([ref.astype(float)-v], unit, scene)
                diff = dict(macro=float(by_scene.mean()))
                if len(by_scene) > 1:
                    leave = scoring.leave(by_scene.ravel())
                    diff.update(leave=[float(leave.min()), float(leave.max())])
                if v.dtype == bool:
                    diff.update(scoring.transition(v, ref))
                change[key] = diff
            record['early_minus'] = change
        answer[name] = record
    return dict(n=len(unit), units=len(np.unique(unit)), groups=len(np.unique(unit//3)),
                scenes=len(np.unique(scene[unit//3])), methods=answer)


def contrasts(raw, name, rows, unit, cases):
    dangers = rows[:, [0, 3]] if name == 'reverse' else rows[:, :1]
    possible = raw['proof'].any(-1).ravel()[dangers].all(1)
    events = {}
    for k in RISKS:
        s = raw['risk__'+k].ravel()[rows]
        hits = raw['hit__'+k].ravel()[rows] if k in READERS else None
        v = flags(name, s, hits)
        v.update(ordered_available=v['ordered'] & possible, ordered_missing=v['ordered'] & ~possible)
        if name == 'main':
            v.update(b_any_alarm=(s[:, 2:] >= 0).any(1), delta_a=s[:, 0]-s[:, 1],
                     abs_delta_b=abs(s[:, 2]-s[:, 3]))
        events[k] = v
    result = summary(events, unit, raw['data__scene'])
    result.update(ceiling=int(possible.sum()), distinct_danger=len(np.unique(dangers)),
                  distinct_available=len(np.unique(dangers[possible])))
    for metric in ('ordered', 'joint'):
        early, old = (events[k][metric] for k in ('early', 'C24'))
        for tag, mask in [('gain', early & ~old), ('loss', ~early & old)]:
            cases['_'.join((name, metric, tag))] = first_case(raw, rows, mask)
    return result


def stability(scores, blocked):
    alarm = scores >= 0
    return dict(alarm_flip=alarm[:, 0] != alarm[:, 1], both_correct=(alarm == blocked).all(1),
                both_wrong=(alarm != blocked).all(1), abs_logit=abs(scores[:, 0]-scores[:, 1]),
                abs_probability=abs(expit(scores[:, 0])-expit(scores[:, 1])))


def first_case(raw, rows, mask):
    """Post-hoc illustration, first row in frozen panel order or original flat order."""
    selected = np.flatnonzero(mask)
    if not len(selected):
        return None
    output = []
    for flat in rows[selected[0]]:
        i, j = divmod(int(flat), raw['actions'].shape[1])
        rec = dict(history=i, column=j, scene=int(raw['scene'][i]), label=str(raw['label'][i, j]),
                   v3=str(raw['v3'][i, j]), movement=raw['actions'][i, j].tolist(), methods={})
        for k in ('early', 'C24', 'G'):
            score = float(raw['risk__'+k][i, j])
            m = dict(logit=score, probability=float(expit(score)), alarm=score >= 0,
                     queued=bool(raw['queue__'+k][i, j]))
            if k in READERS:
                m['places'] = [dict(**c24.location(raw['ids'][i, a]),
                                    offline_hit=bool(raw['proof'][i, j, a]))
                               for a in raw['idx__'+k][i, j]]
            rec['methods'][k] = m
        output.append(rec)
    return output


def after_miss(raw):
    """Paired score diagnostic conditional on no first-site proof. Never reroute the queue."""
    label = raw['label']
    before, after = raw['risk__early'], raw['after__early']
    first = raw['first__early']
    result = {}
    for name, use in [('binary', np.isin(label, ['BLOCK', 'FREE'])),
                      ('danger', label == 'BLOCK'), ('free', label == 'FREE')]:
        ok = use & ~first
        a, b = before[ok], after[ok]
        target = (label == 'BLOCK')[ok]
        result[name] = dict(n=int(ok.sum()), first_hits=int((use & first).sum()),
                            later_hits=int((ok & raw['hit__early']).sum()),
                            decreased=int((b < a).sum()), unchanged=int((b == a).sum()),
                            brier_before=float(((expit(a)-target)**2).mean()),
                            brier_after=float(((expit(b)-target)**2).mean()),
                            raised=int(((a < 0) & (b >= 0)).sum()),
                            dropped=int(((a >= 0) & (b < 0)).sum()))
    return result


def queue(raw):
    """No proof, label or post-query score enters selection. G has no address policy."""
    can = raw['actions'].any(-1) & (raw['v3'] == 'UNKNOWN')
    for k in RISKS:
        order = decision.triage(raw['risk__'+k], can)
        take = c16.queues(order, can, K)
        if k == 'C24':
            require(np.array_equal(take, raw['queue__C24']), 'C24 queue replay')
        raw['queue__'+k] = take
    return can


def candidates(raw, cases):
    can = queue(raw)
    label, proof = raw['label'], raw['proof']
    block, free = label == 'BLOCK', label == 'FREE'
    binary, pending = block | free, block & can
    possible = proof.any(-1)
    require([int((label == k).sum()) for k in c16.LABELS] == [228, 2719, 11, 12, 90]
            and can.sum() == 2348 and pending.sum() == 86 and (block & possible).sum() == 91
            and (pending & possible).sum() == 34, 'C24 population')
    for k in READERS:
        selected = np.take_along_axis(proof, raw['idx__'+k], axis=2)
        hit = selected.any(2)
        if k == 'C24':
            require(np.array_equal(hit, raw['hit__C24']), 'C24 address replay')
        raw['hit__'+k], raw['first__'+k] = hit, selected[..., 0]
    result = {}
    reference = raw['queue__early'] & raw['hit__early']
    for k in RISKS:
        risk, take = raw['risk__'+k], raw['queue__'+k]
        alarm = risk >= 0
        require(take.sum() == 352, 'equal queue cost')
        row = dict(alarms={t: int((alarm & (label == t)).sum()) for t in c16.LABELS},
                   pending_alarm=int((alarm & pending).sum()),
                   missing_alarm=int((alarm & block & ~possible).sum()),
                   silent_possible=int((block & ~alarm & possible).sum()),
                   brier=float(((expit(risk[binary])-block[binary])**2).mean()),
                   selected=int(take.sum()), requests=int(take.sum())*K,
                   ties=c16.cutoff_ties(risk, can, K),
                   selected_by_label={t: int((take & (label == t)).sum()) for t in c16.LABELS},
                   sources={})
        for source in (*READERS, 'dual_geo'):
            found = raw['hit__'+source] & pending & take
            row['sources'][source] = dict(hit=int(found.sum()), silent=int((found & ~alarm).sum()))
        if k in READERS:
            hit = raw['hit__'+k]
            row.update(first=int((block & raw['first__'+k]).sum()), four=int((block & hit).sum()),
                       silent_four=int((block & hit & ~alarm).sum()), pending_four=int((pending & hit).sum()),
                       early_minus_four=c16.paired(raw['hit__early'], hit, raw['scene'], block),
                       early_minus_queued=c16.paired(reference, hit & take, raw['scene'], pending))
        result[k] = row
    old = raw['queue__C24'] & raw['hit__C24']
    for tag, mask in [('silent_queued', pending & reference & (raw['risk__early'] < 0)),
                      ('silent_found', block & raw['hit__early'] & (raw['risk__early'] < 0)),
                      ('queued_gain', pending & reference & ~old), ('queued_loss', pending & old & ~reference)]:
        cases[tag] = first_case(raw, np.arange(block.size)[:, None], mask)
    population = dict(labels={t: int((label == t).sum()) for t in c16.LABELS}, binary=int(binary.sum()),
                      possible=int((block & possible).sum()), eligible=int(can.sum()),
                      pending=int(pending.sum()), pending_possible=int((pending & possible).sum()))
    return dict(population=population, candidates=result, after_miss=after_miss(raw),
                v3=c24.frozen_v3(label, raw['v3']))


def evaluate(raw):
    rows, stable, units = panels(raw)
    cases = {}
    report = candidates(raw, cases)
    pairs = {k: contrasts(raw, k, r, units[k], cases) for k, r in rows.items()}
    controls = {}
    for name, r in stable.items():
        e = {k: stability(raw['risk__'+k].ravel()[r], name == 'all_block') for k in RISKS}
        controls[name] = summary(e, units[name], raw['data__scene'])
    old = report['candidates']['C24']
    require([(pairs[k]['methods']['C24']['ordered'], pairs[k]['methods']['C24']['joint'],
              pairs[k]['methods']['G']['ordered']) for k in PANELS]
            == [(622, 235, 668), (131, 64, 128), (129, 65, 180), (2, 0, 2)]
            and (old['four'], old['pending_four'], old['sources']['C24']['hit']) == (72, 27, 23)
            and abs(report['candidates']['G']['brier']-.04929836331152469) < 1.e-13,
            'historical reference replay')
    return dict(**report, pairs=pairs, stability=controls, cases=cases, physical_review=None)


def main(out, previous, folder, pin):
    raw, inputs = load(previous, folder, pin)
    report = evaluate(raw)
    dump(out/'done.json', dict(script=digest(__file__), inputs=inputs,
                               private=natural.save(out, 'private', raw),
                               summary=dump(out/'summary.json', report)))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:4]), sys.argv[4])

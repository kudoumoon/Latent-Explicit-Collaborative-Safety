"""M15b. F3 CPU scoring. OUT MODEL SITE TARGET PREP CLOCK PARENT BASE SCORE.

BASE and SCORE are the sealed M14b training and scoring directories. The
conditional claim refers to each seed's own top site, never the mean rank pick.
"""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import curve_score as cs, material_score as ms, probe_score, witness_edit
from . import witness_pool_score as ws
from .curve_fit import pinned

BASE = '3753f3050f60469096e8d3f559da7468c639827725c78cd10bf5433e0afa2c3b'
SCORE = '5590a1b6b4e53f7af7483247b3e36184daa6769715c8148dc5307079eaeb182b'
ARMS = ('geometry', 'hy', 'shifted')
MODES = ('scalar', 'compact', 'motion', 'content', 'scramble', 'binary')


def inputs(out, model, site, target, prep, clock, parent, base, score):
    key, meta, old, panel, pairs = ws.inputs(out, base, site, target, prep, clock, parent)
    pin = pinned(out, model)
    check(key == BASE and pinned(out, score) == SCORE, 'M14b receipts')
    prior, train = [json.loads((p/'done.json').read_bytes()) for p in (score, model)]
    check(prior['train'] == BASE and prior['grid'] == ws.GRID and prior['parent'] == meta['parent']
          and digest(score/'cases.npz') == prior['files']['cases.npz'], 'M14b scoring archive')
    expected = dict(architecture='FirstClaim', base=BASE, grid=ws.GRID, parent=meta['parent'],
                    labels=meta['labels'], arms=list(ARMS), modes=list(MODES), seeds=list(ms.SEEDS))
    check(all(train[k] == v for k, v in expected.items()), 'claim editions')
    for arm in ARMS:
        for seed in ms.SEEDS:
            for k in range(4):
                tr, te = np.flatnonzero(panel['fold'] != k), np.flatnonzero(panel['fold'] == k)
                ck = witness_edit.checkpoint(model, train, f'{arm}_{seed}_{k}', tr, te)
                check((ck['arm'], ck['seed'], ck['fold']) == (arm, seed, k), 'claim partition')
    return pin, train, meta, old, prior, panel, pairs


def verify_claim(row, first, fixed):
    pick = row['pick']
    check(pick.dtype == np.int64 and np.array_equal(pick, first), 'changed top site')
    check(row['fixed'].dtype == np.float32 and np.array_equal(row['fixed'], fixed),
          'fixed logit drift')
    for mode in MODES:
        prob, blank = row[mode+'_prob'], row[mode+'_blank']
        for p in (prob, blank):
            check(p.dtype == np.float32 and p.shape == (*pick.shape, 3)
                  and ((p >= 0.) & (p <= 1.)).all()
                  and np.allclose(p.sum(-1, dtype=float), 1., atol=1.e-6, rtol=0),
                  'conditional probabilities '+mode)
        check(not blank[..., 1].any() and not prob[..., 1][pick < 0].any(),
              'claim without nomination')
        check(np.allclose(prob[pick < 0], blank[pick < 0], atol=1.e-6, rtol=0),
              'changed empty nomination')


def truth(panel, picks):
    """An inactive site contradicts attribution, not necessarily collision."""
    h, a = np.indices(panel['code'].shape)
    present = picks >= 0
    idx = picks.clip(min=0)
    active = panel['masks_active'][h, idx]
    local = panel['local'][h, a, idx]
    positive = present & (local == 1)
    known = present & (~active | (local >= 0)) & (panel['code'] % 2 == 0)
    check(not (positive & (~active | (panel['code'] < 2))).any(), 'inconsistent witness')
    return positive, known


def audit(fixed, prob, blank, positive):
    """Substitute the blank prediction per seed, then combine total risks."""
    complement = 1.-ms.probability(fixed)
    risk = 1.-complement*prob[..., 0]
    empty = 1.-complement*blank[..., 0]
    return dict(risk=risk, empty=empty, only=np.where(positive, risk, empty),
                removed=np.where(positive, empty, risk))


def nominations(panel, picks, positive):
    ordered = np.sort(picks, axis=0)
    distinct = (ordered[0] >= 0).astype(int) + (np.diff(ordered, axis=0) > 0).sum(0)
    code = panel['code']
    scored = (panel['local'] == 1).any(-1)
    result = {}
    for name, mask in [('all', np.ones_like(scored)), ('physical', scored), ('active', code == 2),
                       ('original_active', (code == 2) & (np.arange(code.shape[1]) == 0))]:
        hit = positive[:, mask]
        counts = np.bincount(distinct[mask], minlength=len(picks)+1)
        result[name] = dict(n=int(mask.sum()), union_histogram=counts.tolist(),
                            union_sites=int(distinct[mask].sum()),
                            nominated=((picks[:, mask] >= 0).sum(1)).tolist(),
                            hit=hit.sum(1).tolist(), any_hit=int(hit.any(0).sum()),
                            all_hit=int(hit.all(0).sum()))
    return result, distinct


def action_values(panel, pairs, risk):
    code = panel['code']
    values = probe_score.compare(code, panel, pairs, risk)
    h, a, j, b = pairs['swap'].T
    left, right = risk[h, a] >= ms.THRESHOLD, risk[j, b] >= ms.THRESHOLD
    values.update(swap_quiet=(h, ~left & ~right), swap_double=(h, left & right),
                  swap_reversed=(h, ~left & right))
    for key in ('swap_both', 'swap_win', 'swap_tie'):
        values['original_'+key] = h[a == 0], values[key][1][a == 0]
    error = (risk.astype(float)-(code > 0))**2
    values['original_brier'] = np.arange(len(code)), error[:, 0]
    action = np.indices(code.shape)[1]
    for name, mask in [('stop', action == 1), ('expanded', action >= 2)]:
        values[name+'_brier'] = np.where(mask)[0], error[mask]
        for key, category, bad in [('miss', code > 0, risk < ms.THRESHOLD),
                                   ('false_free', (code == 0) & ~panel['contact'], risk >= ms.THRESHOLD),
                                   ('false_contact', panel['contact'], risk >= ms.THRESHOLD)]:
            use = mask & category
            values[name+'_'+key] = np.where(use)[0], bad[use]
    for name, use in [('active', code == 2), ('fixed', code == 1), ('dual', code == 3),
                      ('free', (code == 0) & ~panel['contact']), ('contact', panel['contact'])]:
        values[name+'_brier'] = np.where(use)[0], error[use]
    return values


def attribution(panel, row, rank):
    code = panel['code']
    original = np.arange(code.shape[1]) == 0
    alarm = {k: v >= ms.THRESHOLD for k, v in row.items()}
    decisive = alarm['risk'] & alarm['only'] & ~alarm['removed']
    gained = alarm['risk'] & (rank < ms.THRESHOLD)
    values = {}
    for name, mask in [('active', code == 2), ('original', original & (code > 0)),
                       ('danger', code > 0), ('legal', code == 0)]:
        h = np.where(mask)[0]
        for key, flag in alarm.items():
            values[f'{name}_{key}_alarm'] = h, flag[mask]
        values[name+'_decisive'] = h, decisive[mask]
        values[name+'_gained_decisive'] = h, (decisive & gained)[mask]
    return values


def calibration(prob, positive, known, component):
    """Pool scored seed/action pairs, since the nominated sites can differ."""
    x, y = prob[known].astype(float), positive[known]
    h = np.where(known)[-2]
    values = dict(claim_brier=(h, (x-y)**2), positives=(h, y),
                  misses=(h[y], x[y] < ms.THRESHOLD),
                  false_alarms=(h[~y], x[~y] >= ms.THRESHOLD))
    result, counts, detail = cs.summarize(cs.component_sums(values, component))
    return dict(**result['micro'], n=counts['claim_brier']['n'],
                macro_brier=result['macro']['claim_brier'], by_component=detail)


def paired(values, rank, component):
    selected = {k: values[k] for k in rank if not k.endswith('_tie')
                and k not in ('swap_double', 'swap_quiet')}
    totals = cs.component_sums(selected, component)
    before = cs.component_sums({k: rank[k] for k in selected}, component)
    report, detail = ms.paired(selected, rank, totals, before, component)
    return {k: dict(gain=v['gain'], loss=v['loss'], macro_delta=v['macro_delta'],
                    by_component={name: detail[k][name] for name in ('gain', 'loss')})
            for k, v in report.items()}


def read_arm(model, train, parent, old, base, meta, saved, panel, arm, cases):
    refs, claims, baseline = {}, [], {}
    for seed in ms.SEEDS:
        with ws.draw.check_npz(parent, old, arm, seed) as z:
            refs[seed] = {k: z[k] for k in ('fixed', 'source', 'valid')}
    for tag, row in ws.predictions(base, meta, arm, 'rank', refs, panel):
        prefix = f'{arm}_rank_{tag}_'
        picks = ws.ss.nominations(row['support'])['picks']
        check(np.array_equal(picks, saved[prefix+'picks'])
              and np.array_equal(row['risk'], saved[prefix+'risk']), 'M14b replay')
        cases[prefix+'pick'] = picks[..., 0]
        cases[prefix+'risk'] = baseline[tag] = row['risk']
        if tag == 'mean':
            continue
        with ws.draw.check_npz(model, train, arm, int(tag)) as z:
            claim = dict(z)
        verify_claim(claim, picks[..., 0], refs[int(tag)]['fixed'])
        claims.append(claim)
    return {k: np.stack([claim[k] for claim in claims]) for k in claims[0]}, baseline


def main(out, model, site, target, prep, clock, parent, base, score):
    pin, train, meta, old, prior, panel, pairs = inputs(
        out, model, site, target, prep, clock, parent, base, score)
    component = panel['component']
    cases = {k: panel[k] for k in ('code', 'component', 'contact', 'fold', 'local', 'masks_active')}
    cases.update(pairs)
    methods, changes, budget, counts = {}, {}, {}, {}
    with np.load(score/'cases.npz') as saved:
        check(all(np.array_equal(saved[k], v) for k, v in cases.items() if k != 'masks_active'),
              'M14b evaluation roster')
        for arm in ARMS:
            claims, rank = read_arm(model, train, parent, old, base, meta, saved, panel, arm, cases)
            positive, known = truth(panel, claims['pick'])
            budget[arm], cases[arm+'_union'] = nominations(panel, claims['pick'], positive)
            cases.update({arm+'_'+k: v for k, v in claims.items()})
            cases[arm+'_positive'], cases[arm+'_known'] = positive, known
            methods[arm], changes[arm], original = {'rank': {}}, {}, {}
            for tag, risk in rank.items():
                values = original[tag] = action_values(panel, pairs, risk)
                stat, denom, detail = cs.summarize(cs.component_sums(values, component))
                reference = prior['methods'][arm]['rank'][tag]['micro']
                check(all(stat['micro'][k] == v for k, v in reference.items() if k in values),
                      'rank metrics')
                check(counts.setdefault('rank', denom) == denom, 'rank denominator')
                methods[arm]['rank'][tag] = dict(micro=stat['micro'], macro=stat['macro'],
                                                 by_component=detail)
            for mode in MODES:
                methods[arm][mode], changes[arm][mode] = {}, {}
                prob = claims[mode+'_prob']
                raw = audit(claims['fixed'], prob, claims[mode+'_blank'], positive)
                for i, tag in enumerate(rank):
                    mean = tag == 'mean'
                    row = {k: v.mean(0) if mean else v[i] for k, v in raw.items()}
                    cases.update({f'{arm}_{mode}_{tag}_{k}': v for k, v in row.items()})
                    values = action_values(panel, pairs, row['risk'])
                    values.update(attribution(panel, row, rank[tag]))
                    stat, denom, detail = cs.summarize(cs.component_sums(values, component))
                    check(counts.setdefault('claim', denom) == denom, 'claim denominator')
                    span = slice(None) if mean else slice(i, i+1)
                    local = None if mode == 'binary' else calibration(
                        prob[span, ..., 1], positive[span], known[span], component)
                    methods[arm][mode][tag] = dict(
                        micro=stat['micro'], macro=stat['macro'], by_component=detail, claim=local,
                        swap_success=ms.swap_success(pairs, values['swap_both'][1], component))
                    changes[arm][mode][tag] = paired(values, original[tag], component)
                print(arm, mode, methods[arm][mode]['mean']['micro'], flush=True)
    files = {'cases.npz': ws.signature_targets.save(out, 'cases.npz', **cases)}
    seal(out, train=pin, parent=meta['parent'], base=BASE, score=SCORE, grid=ws.GRID,
         site=prior['site'], public=prior['public'], clock=prior['clock'], target=prior['target'],
         script=digest(Path(__file__)), files=files, arms=ARMS, modes=MODES, seeds=ms.SEEDS,
         components=np.unique(component).tolist(), threshold=ms.THRESHOLD, methods=methods,
         paired=changes, nominations=budget, denominators=counts,
         scope='F3 development OOF only. Cached observations. No new paid queries or execution.',
         scoring='Per seed, total risk = 1 - (1-fixed)*P(no activity | no fixed danger). '
                 'Average total risks after per-seed interventions. Only keeps certified '
                 'penetrating top sites, removed substitutes blank for those sites, empty '
                 'substitutes blank everywhere. Decisive requires full and only alarms with '
                 'removed quiet. Gained also requires a quiet rank baseline. Sensitivity only. '
                 'Claim Brier pools individual known seed-site outcomes with no fixed danger. '
                 'Nonmembers are attribution negatives. Binary has no claim score. Union '
                 'histograms count actions with 0 through 3 distinct nominated sites. '
                 'Seed arrays follow seeds. Component arrays hold counts and sums. '
                 'Paired gains and losses compare with own rank. Macro delta is raw change.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

"""M16c. CPU cross-replay of support and calibration. OUT FIT SCORE OLD_FIT OLD_SCORE."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from . import rigid_score as rs
from .curve_fit import pinned

OLD_FIT = '985ed6d8d82d0350b576db0aef4f0f19c7bacfcc12da66ef15269cd3bb9f12a2'
OLD_SCORE = 'd07b6f608c8b7de99970f8f728b0a8583723a6a1db86ff33055c1414370d0a25'
VARIANTS = ('original', 'match', 'trust', 'both')
NATIVE = dict(old='original', new='both')
PANEL = (*rs.ROSTER, 'local', 'masks_active', 'stable', 'source',
         'stable_hy_repeat_risk', 'activity_hy_repeat_risk')


def inputs(out, fit, score, old_fit, old_score):
    paths = dict(fit=fit, score=score, old_fit=old_fit, old_score=old_score)
    pins = {k: pinned(out, d) for k, d in paths.items()}
    check(pins['old_fit'] == OLD_FIT and pins['old_score'] == OLD_SCORE, 'M16a versions')
    meta = {k: json.loads((d/'done.json').read_bytes()) for k, d in paths.items()}
    train, earlier = meta['fit'], meta['old_fit']
    fields = ('architecture', 'seeds', 'arms', 'modes', 'identity', 'clock', 'cache',
              'labels', 'public', 'target', 'data', 'group', 'owners')
    check(train['estimator'] == 'Density' and train['reference'] == OLD_FIT
          and all(train[k] == earlier[k] for k in fields),
          'different training inputs or source prior')
    for prefix in ('old_', ''):
        result = meta[prefix+'score']
        path = paths[prefix+'score']/'cases.npz'
        check(result['train'] == pins[prefix+'fit'] and result['script'] == digest(Path(rs.__file__))
              and digest(path) == result['files']['cases.npz'], 'unmatched rigid scores')
    check(all(meta['score'][k] == meta['old_score'][k] for k in
              ('claims', 'static', 'pairs', 'threshold', 'components', 'denominators')),
          'different evaluation inputs')
    with np.load(old_score/'cases.npz') as old, np.load(score/'cases.npz') as new:
        panel = {k: old[k] for k in PANEL}
        check(all(np.array_equal(new[k], v) for k, v in panel.items()), 'changed scoring panel')
    return pins, meta, panel


def verify_support(q, source):
    """Every positive sweep must carry its unchanged source probability."""
    rs.field(q, 'support', (*rs.SHAPE, rs.SIZE))
    check(((q >= 0.) & (q <= 1.)).all(), 'support range')
    h, a, j = np.where(q > 0.)
    check(np.allclose(q[h, a, j], rs.cs.ms.probability(source)[h, j], atol=1.e-6, rtol=0),
          'changed identity gate')


def vote_fields(vote, effective, available, member):
    shape = (len(member), 3, member.shape[1])
    rs.field(vote, 'vote', shape, np.float64)
    rs.field(effective, 'effective', shape[:2], np.float64)
    mass = vote.sum(-1)
    check(available.shape == shape and available.dtype == bool and not vote[~available].any()
          and (vote >= 0.).all() and np.allclose(mass, 1., rtol=0., atol=1.e-6),
          'vote mask or normalization')
    normalized = vote/mass[..., None]
    actual = 1./np.square(normalized).sum(-1)
    check(np.allclose(effective, actual, rtol=1.e-6, atol=0.), 'effective sample size')
    return dict(member_mass=(normalized*member[:, None]).sum(-1), effective=effective)


def summarize_votes(votes, arm, cases):
    summary = {}
    for cal, rows in votes.items():
        fields = {k: np.stack([r[k] for r in rows]) for k in ('member_mass', 'effective')}
        cases.update({f'{arm}_{cal}_{k}': v for k, v in fields.items()})
        summary[cal] = {}
        for i, tag in enumerate(rs.TAGS):
            selected = rs.select(fields, i)
            high_background = selected['member_mass'] < .5
            summary[cal][tag] = dict(
                member_mass=float(selected['member_mass'].mean()),
                effective=float(selected['effective'].mean()),
                by_time={k: v.mean(0).tolist() for k, v in selected.items()},
                member_below_half=int(high_background.sum()), n=int(high_background.size))
    return summary


def read_arm(arm, panel, fit, old_fit, meta):
    models, support = {}, {v: [] for v in VARIANTS}
    for cal, folder, key in [('old', old_fit, 'old_fit'), ('new', fit, 'fit')]:
        rows, _, source = rs.read_arm(folder, meta[key], arm, panel)
        check(np.array_equal(source, panel['source']), 'different source logits')
        models[cal] = rows['rigid']
        support[NATIVE[cal]] = [r['support'] for r in rows['rigid']]
    votes = {k: [] for k in NATIVE}
    for i, seed in enumerate(rs.SEEDS):
        with rs.cs.ws.draw.check_npz(fit, meta['fit'], arm, seed) as z:
            available = z['available']
            with rs.cs.ws.draw.check_npz(old_fit, meta['old_fit'], arm, seed) as old:
                pairs = [('prior_effective', 'effective'), ('prior_point', 'point_motion'),
                         ('prior_past', 'past'), ('available', 'available')]
                check(all(np.array_equal(z[k], old[ref]) for k, ref in pairs)
                      and np.array_equal(z['original_support'], support['original'][i]),
                      'original motion or support replay')
            for cal, prefix in [('old', 'prior_'), ('new', '')]:
                votes[cal].append(vote_fields(z[prefix+'vote'], z[prefix+'effective'],
                                              available, panel['masks_active']))
            for v in ('match', 'trust'):
                support[v].append(z[v+'_support'])
        for v in VARIANTS:
            verify_support(support[v][i], panel['source'][i])
    return models, support, votes


def replay(panel, models, support):
    """Reuse a native probability only for an identical calibration input."""
    rows = []
    for base, q in zip(models, support, strict=True):
        peak = q.max(-1)
        calibrated = rs.cs.ws.readout(0., peak, base['weight'], base['bias']).astype(np.float32)
        activity = np.where(peak == base['support'].max(-1), base['activity'], calibrated)
        rows.append(rs.intervene(dict(base, support=q, activity=activity), panel))
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def changes(code, left, right, activity):
    """Return all mean alarm transitions, with a strict positive-site sensitivity check."""
    before, after = left['risk'] >= .5, right['risk'] >= .5
    danger = code == 2 if activity else code > 0
    gained = ~before & after & danger
    lost = before & ~after & danger
    decisive = (right['only'] >= .5) & (right['removed'] < .5)
    prior_decisive = (left['only'] >= .5) & (left['removed'] < .5)
    events = dict(gained=gained, gained_decisive=gained & decisive,
                  lost=lost, lost_decisive=lost & prior_decisive,
                  legal_repaired=(code == 0) & before & ~after,
                  legal_new=(code == 0) & ~before & after)
    return {k: np.argwhere(v).tolist() for k, v in events.items()}


def evaluate(panel, arm, law, cal, variant, active, rank, cases, counts, archived, report):
    f = panel['stable'] if law == 'stable' else 0.
    raw = {k: f+(1.-f)*v for k, v in active.items()}
    cases.update({f'{law}_{arm}_{cal}_{variant}_{k}': v for k, v in raw.items()})
    native = NATIVE[cal] == variant
    if native:
        check(all(np.array_equal(v, archived[f'{law}_{arm}_rigid_{k}'])
                  for k, v in raw.items()), 'native prediction replay')
    stats, units = {}, {}
    for i, tag in enumerate(rs.TAGS):
        base = panel[f'{law}_hy_repeat_risk']
        reference = base.mean(0) if tag == 'mean' else base[i]
        row = rs.select(raw, i)
        values = rs.measurements(panel, row, reference, law == 'activity', rank[i])
        stats[tag] = rs.summarize(values, panel['component'], counts, law)
        units[tag] = {k: values[k] for k in rs.prior.PAIRED if k in values}
        if native:
            check(stats[tag] == report['methods'][law][arm]['rigid'][tag],
                  'native metrics replay')
    return stats, units, rs.select(raw, -1)


def compare(panel, law, units, means):
    def contrast(left, right):
        delta = {tag: rs.cs.paired(units[right][tag], units[left][tag], panel['component'])
                 for tag in rs.TAGS}
        flips = changes(panel['code'], means[left], means[right], law == 'activity')
        return delta, flips

    paired, recoveries = {}, {}
    for cal in NATIVE:
        paired[cal], recoveries[cal] = {}, {}
        for v in VARIANTS[1:]:
            paired[cal][v], recoveries[cal][v] = contrast((cal, 'original'), (cal, v))
    for key, old, new in [('end_to_end', 'original', 'both'),
                          ('calibration_original', 'original', 'original'),
                          ('calibration_both', 'both', 'both')]:
        paired[key], recoveries[key] = contrast(('old', old), ('new', new))
    return paired, recoveries


def main(out, fit, score, old_fit, old_score):
    pins, meta, panel = inputs(out, fit, score, old_fit, old_score)
    methods, paired, recoveries = ({law: {} for law in rs.LAWS} for _ in range(3))
    cases, counts, vote_summary = dict(panel), {}, {}
    with np.load(old_score/'cases.npz') as old, np.load(score/'cases.npz') as new:
        for arm in rs.ARMS:
            models, support, votes = read_arm(arm, panel, fit, old_fit, meta)
            vote_summary[arm] = summarize_votes(votes, arm, cases)
            units, means = ({law: {} for law in rs.LAWS} for _ in range(2))
            for law in rs.LAWS:
                methods[law][arm] = {cal: {} for cal in NATIVE}
            for variant, fields in support.items():
                name = f'{arm}_{variant}'
                ranks = rs.ranks([dict(support=q) for q in fields], name, panel, cases)
                for cal, archive, result in [('old', old, meta['old_score']), ('new', new, meta['score'])]:
                    if NATIVE[cal] == variant:
                        check(all(np.array_equal(cases[name+k], archive[arm+'_rigid'+k])
                                  for k in ('_picks', '_mean_picks')), 'native site replay')
                    active = replay(panel, models[cal], fields)
                    for law in rs.LAWS:
                        stats, units[law][cal, variant], means[law][cal, variant] = evaluate(
                            panel, arm, law, cal, variant, active, ranks, cases, counts, archive, result)
                        methods[law][arm][cal][variant] = stats
            for law in rs.LAWS:
                paired[law][arm], recoveries[law][arm] = compare(panel, law, units[law], means[law])
                print(law, arm, recoveries[law][arm]['end_to_end'], flush=True)
    check(counts == meta['old_score']['denominators'], 'changed denominators')
    files = {'cases.npz': rs.cs.ws.signature_targets.save(out, 'cases.npz', **cases)}
    old = meta['old_score']
    result = dict(**pins, pin=old['pin'], order=old['order'], files=files, script=digest(Path(__file__)),
                  arms=rs.ARMS, seeds=rs.SEEDS, variants=VARIANTS, threshold=.5,
                  components=old['components'], methods=methods, denominators=counts,
                  paired=paired, recoveries=recoveries, vote_summary=vote_summary,
                  votes='Normalize each archived vote by its sum. Member mass sums true member '
                  'weights. Effective count is inverse squared weight sum. Average histories '
                  'and times equally, by_time follows frames 24, 36 and 42. Mean averages seeds '
                  'before counting history-times with member mass below half.',
                  scope='F3 development OOF only. No execution. Only done.json is public. '
                  'Readout interventions on jointly fitted factors do not identify independent '
                  'causal effects of matching, weighting or training.',
                  scoring='As in rigid_score, including M15d repeat for active_gained_decisive. '
                  'Old and new select the arm, fold and seed calibration. Within each, matched '
                  'changes compare match, trust and both with original support. End_to_end '
                  'compares new both against old original. Calibration contrasts replace only '
                  'the law on the named support. Micro counts except Brier means. Macro averages '
                  'supported components. Component arrays follow components. Recoveries are '
                  'mean alarm changes at [history, action], zero based. Activity excludes '
                  'fixed-positive endpoints. Gained and lost are danger alarms. Decisive subsets '
                  'require only certified sites to suffice and removal to silence the alarm '
                  'on the alarming side. Legal changes combine free and contact.')
    with (out/'done.json').open('x') as fp:
        json.dump(result, fp, allow_nan=False, separators=(',', ':'))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

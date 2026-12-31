"""M15d. F3 OOF scoring. OUT FIT CLAIMS STATIC. Only done.json is public."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from . import claim_score as cs, curve_score, fixed_replay as fr, signature_fit as sf
from .curve_fit import pinned

CLAIMS = '0640d9d69aef3468607fe3b2b8d659ac0546aa50998fa83d87e9f165d847dc37'
STATIC = '604cbd4e5f4e96ef73e5df560301a33ff0ffcfbd62e2df2679135dadc322cb9e'
ARMS = cs.ARMS
SEEDS = cs.ms.SEEDS
MODES = ('repeat', 'paired', 'shuffle', 'endpoints', 'history', 'action')
LAWS = ('stable', 'm4', 'activity')
COMMON = ('brier', 'active_miss', 'false_free', 'false_contact', 'legal_risk_alarm',
          'original_active_miss', 'original_false_free', 'swap_both', 'swap_win', 'swap_tie',
          'original_swap_both', 'swap_double', 'swap_quiet', 'swap_reversed', 'alt_both',
          'active_brier', 'active_empty_alarm', 'active_only_alarm', 'active_removed_alarm',
          'active_decisive', 'active_gained_decisive')
TOTAL = ('miss', 'fixed_miss', 'dual_miss', 'original_miss', 'original_decisive',
         'release_keep', 'original_brier')
PAIRED = ('miss', 'fixed_miss', 'active_miss', 'dual_miss', 'false_free', 'false_contact',
          'original_miss', 'original_active_miss', 'original_false_free', 'swap_both', 'swap_win',
          'original_swap_both', 'alt_both', 'active_decisive', 'brier')


def inputs(out, fit, claims, static):
    pin = pinned(out, fit)
    check(pinned(out, claims) == CLAIMS and pinned(out, static) == STATIC, 'M15 receipts')
    train, prior, fixed = [json.loads((path/'done.json').read_bytes())
                           for path in (fit, claims, static)]
    check(train['architecture'] == 'ContrastClaim' and train['base'] == cs.BASE == prior['base']
          and train['arms'] == list(ARMS) and train['modes'] == list(MODES)
          and train['seeds'] == list(SEEDS) and fixed['score'] == CLAIMS
          and all(train[k] == prior[k] for k in ('parent', 'grid', 'public', 'target'))
          and all(train[k] == fixed[k] for k in ('data', 'group', 'owners'))
          and train['labels'] == sf.LABELS and train['identity'] == sf.PARENT
          and train['cache'] == sf.CACHE
          and all(digest(d/'cases.npz') == m['files']['cases.npz']
                  for d, m in ((claims, prior), (static, fixed))), 'M15 inputs')
    roster = ('code', 'component', 'contact', 'fold', 'swap', 'alt', 'release', 'same', 'reverse')
    with np.load(claims/'cases.npz') as z, np.load(static/'cases.npz') as f:
        panel = {k: z[k] for k in (*roster, 'local', 'masks_active')}
        check(all(np.array_equal(panel[k], f[k]) for k in roster), 'different scoring panels')
        panel['stable'] = f['stable_fixed']
        panel['m4'] = f['m4_fixed']
        panel['reference'] = f['stable_hy_content']
    code = panel['code']
    h, a, j, b = panel['swap'].T
    check(np.bincount(code.ravel()).tolist() == [981, 249, 54, 42] and len(h) == 90
          and (code[h, a] == 2).all() and (code[j, b] == 0).all()
          and len(panel['alt']) == 208, 'conditional roster')
    controls = {s: {m: {k: fixed['combined'][s][m][k] for k in fr.KEYS}
                    for m in ('hy_content', 'hy_binary')} for s in ('single', 'stable')}
    return pin, train, prior, panel, controls


def validate(rows, pick, fixed, old_prob, old_blank):
    check(rows['pick'].dtype == np.int64 and np.array_equal(rows['pick'], pick), 'changed pick')
    check(rows['fixed'].dtype == np.float32 and np.array_equal(rows['fixed'], fixed),
          'changed fixed logits')
    for mode in MODES:
        prob, blank = rows[mode+'_prob'], rows[mode+'_blank']
        for p in (prob, blank):
            check(p.shape == (*pick.shape, 3) and p.dtype == np.float32
                  and ((p >= 0.) & (p <= 1.)).all()
                  and np.allclose(p.sum(-1, dtype=float), 1., rtol=0, atol=1.e-6),
                  mode+' conditional distribution')
        check(not blank[..., 1].any() and not prob[..., 1][pick < 0].any()
              and np.allclose(prob[pick < 0], blank[pick < 0], rtol=0, atol=1.e-6),
              'claim without nomination')
    errors = {}
    for key, ref in [('prob', old_prob), ('blank', old_blank)]:
        diff = np.max(np.abs(rows['repeat_'+key].astype(float)-ref), axis=(1, 2, 3))
        check((diff <= 1.e-6).all(), 'content replay '+key+' '+str(diff))
        errors[key] = diff.tolist()
    return errors


def read_arm(fit, train, saved, panel, arm):
    fold = panel['fold']
    forecasts = []
    for seed in SEEDS:
        for k in range(4):
            tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            ck = cs.witness_edit.checkpoint(fit, train, f'{arm}_{seed}_{k}', tr, te)
            check((ck['arm'], ck['seed'], ck['fold']) == (arm, seed, k), 'checkpoint split')
        with cs.ws.draw.check_npz(fit, train, arm, seed) as z:
            forecasts.append(dict(z))
    rows = {k: np.stack([r[k] for r in forecasts]) for k in forecasts[0]}
    errors = validate(rows, saved[arm+'_pick'], saved[arm+'_fixed'],
                      saved[arm+'_content_prob'], saved[arm+'_content_blank'])
    check(np.array_equal(cs.ms.probability(rows['fixed']), panel['m4']), 'M4 fixed branch')
    positive, known = cs.truth(panel, rows['pick'])
    check(np.array_equal(positive, saved[arm+'_positive'])
          and np.array_equal(known, saved[arm+'_known']), 'site assessment')
    return rows, positive, known, errors


def intervene(fixed, prob, blank, positive):
    """Use M15c probability arithmetic for stable. Zero fixed gives activity alone."""
    def union(p):
        active = 1.-p[..., 0].astype(float)
        return fixed+(1.-fixed)*active
    risk, empty = union(prob), union(blank)
    return dict(risk=risk, empty=empty, only=np.where(positive, risk, empty),
                removed=np.where(positive, empty, risk))


def metrics(panel, row, reference, activity):
    risk = row['risk']
    code = panel['code']
    values = cs.action_values(panel, panel, risk)
    values.update(cs.attribution(panel, row, reference))
    h = np.flatnonzero(code[:, 0] == 2)
    values['original_active_miss'] = h, risk[h, 0] < cs.ms.THRESHOLD
    if activity:
        # Conditional source scores have no fixed-positive targets. The 90 swaps
        # already satisfy this constraint. Equal-length alternatives need filtering.
        use = code % 2 == 0
        values['brier'] = np.where(use)[0], (risk[use]-(code[use] == 2))**2
        h, a, j, b = panel['alt'].T
        valid = use[h, a] & use[j, b]
        values['alt_both'] = h[valid], values['alt_both'][1][valid]
    return {key: values[key] for key in (COMMON if activity else COMMON+TOTAL)}


def evaluate(panel, arm, rows, positive, law, cases, counts):
    component = panel['component']
    baseline, methods, changes = {}, {}, {}
    for mode in MODES:
        prob, blank = rows[mode+'_prob'], rows[mode+'_blank']
        if law == 'm4':
            raw = cs.audit(rows['fixed'], prob, blank, positive)
        else:
            raw = intervene(panel['stable'] if law == 'stable' else 0., prob, blank, positive)
        if law == 'stable' and arm == 'hy' and mode == 'repeat':
            check(np.allclose(raw['risk'], panel['reference'], atol=1.e-6, rtol=0),
                  'M15c stable content replay')
        for key, v in raw.items():
            cases[f'{law}_{arm}_{mode}_{key}'] = v
        for i, tag in enumerate((*map(str, SEEDS), 'mean')):
            row = {k: v.mean(0) if tag == 'mean' else v[i] for k, v in raw.items()}
            if mode == 'repeat':
                baseline[tag] = row['risk'], {}
            ref, old = baseline[tag]
            values = metrics(panel, row, ref, law == 'activity')
            result, denom, _ = curve_score.summarize(curve_score.component_sums(values, component))
            check(counts.setdefault(law, denom) == denom, 'matched denominators')
            methods.setdefault(mode, {})[tag] = {k: result[k] for k in ('micro', 'macro')}
            if mode == 'repeat':
                old.update({k: values[k] for k in PAIRED if k in values})
            else:
                changes.setdefault(mode, {})[tag] = cs.paired(values, old, component)
    return methods, changes


def main(out, fit, claims, static):
    pin, train, prior, panel, controls = inputs(out, fit, claims, static)
    methods, paired = ({law: {} for law in LAWS} for _ in range(2))
    errors, counts, calibration = {}, {}, {}
    cases = {k: v for k, v in panel.items() if k not in ('reference', 'local', 'masks_active')}
    with np.load(claims/'cases.npz') as saved:
        for arm in ARMS:
            rows, positive, known, errors[arm] = read_arm(fit, train, saved, panel, arm)
            cases.update({arm+'_'+k: v for k, v in rows.items()})
            cases[arm+'_positive'], cases[arm+'_known'] = positive, known
            calibration[arm] = {}
            for mode in MODES:
                summary = cs.calibration(rows[mode+'_prob'][..., 1], positive, known, panel['component'])
                calibration[arm][mode] = {k: v for k, v in summary.items() if k != 'by_component'}
            for law in LAWS:
                methods[law][arm], paired[law][arm] = evaluate(
                    panel, arm, rows, positive, law, cases, counts)
                print(law, arm, methods[law][arm]['paired']['mean']['micro'], flush=True)
    files = {'cases.npz': cs.ws.signature_targets.save(out, 'cases.npz', **cases)}
    report = dict(pin=prior['pin'], order=prior['order'], train=pin, claims=CLAIMS, static=STATIC,
                  base=cs.BASE, script=digest(Path(__file__)), files=files, arms=ARMS, modes=MODES,
                  seeds=SEEDS, components=np.unique(panel['component']).tolist(),
                  threshold=cs.ms.THRESHOLD, methods=methods, paired=paired, denominators=counts,
                  controls=controls, calibration=calibration, replay_max_error=errors,
                  scope='F3 development only. No execution. Only done.json is public.',
                  scoring='Stable primary, M4 sensitivity. Activity uses 1-p0 on true fixed-negative '
                  'actions and pairs. Mean probabilities after per-seed interventions. Only retains '
                  'certified first sites, removed blanks them, empty blanks all nominations. '
                  'Decisive requires full and only alarms with removed quiet. Gained also requires '
                  'repeat quiet. Readout sensitivity only. Claim calibration pools known seed-sites. '
                  'Micro counts except Brier means. Macro averages supported component rates. '
                  'Paired compares to same arm and law repeat, raw macro delta and unit gain/loss. '
                  'Paired arrays follow component order. Controls copied from M15c.')
    with (out/'done.json').open('x') as fp:
        json.dump(report, fp, allow_nan=False, separators=(',', ':'))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

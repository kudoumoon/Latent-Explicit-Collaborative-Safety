"""M16a. CPU-only F3 development OOF replay. OUT FIT CLAIMS STATIC PAIRS."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import SHAPE, SIZE, check, digest
from . import claim_score as cs, contrast_claim_score as prior, curve_score, signature_score
from .curve_fit import pinned

PAIRS = '8fe08aa4d6582fd84481696080b49fc1c7c4f8a0fa1a7b1b843db252bc5584b1'
ARMS, SEEDS = prior.ARMS, prior.SEEDS
MODES = ('rigid', 'point', 'translation')
LAWS = ('stable', 'activity')
REFERENCES = ('repeat', 'endpoints', 'shuffle')
ABLATIONS = ('geometry_rigid', 'shifted_rigid', 'hy_point', 'hy_translation')
TAGS = (*map(str, SEEDS), 'mean')
ROSTER = ('code', 'component', 'contact', 'fold', 'swap', 'alt', 'release', 'same', 'reverse')
READOUTS = ('risk', 'only', 'removed', 'empty')


def inputs(out, fit, claims, static, pairs):
    pin = pinned(out, fit)
    check([pinned(out, d) for d in (claims, static, pairs)] ==
          [prior.CLAIMS, prior.STATIC, PAIRS], 'M15 receipts')
    train, labels, fixed, old = [json.loads((d/'done.json').read_bytes())
                                 for d in (fit, claims, static, pairs)]
    check(all(digest(d/'cases.npz') == m['files']['cases.npz']
              for d, m in ((claims, labels), (static, fixed), (pairs, old))), 'M15 cases')
    check(train['architecture'] == 'RigidField' and train['arms'] == list(ARMS)
          and train['seeds'] == list(SEEDS) and train['modes'] == list(MODES)
          and train['identity'] == prior.sf.PARENT and train['clock'] == labels['clock']
          and train['cache'] == prior.sf.CACHE and train['labels'] == prior.sf.LABELS
          and all(train[k] == fixed[k] == labels[k] for k in ('public', 'target'))
          and all(train[k] == fixed[k] for k in ('data', 'group', 'owners'))
          and old['claims'] == fixed['score'] == prior.CLAIMS and old['static'] == prior.STATIC,
          'rigid input editions')
    with np.load(claims/'cases.npz') as z, np.load(static/'cases.npz') as f, \
            np.load(pairs/'cases.npz') as p:
        panel = {k: z[k] for k in (*ROSTER, 'local', 'masks_active')}
        check(all(np.array_equal(panel[k], other[k]) for other in (f, p) for k in ROSTER),
              'different scoring panels')
        panel['stable'] = f['stable_fixed']
        check(np.array_equal(panel['stable'], p['stable'])
              and np.array_equal(p['stable_hy_repeat_risk'], f['stable_hy_content']),
              'stable replay')
        refs = {f'{law}_hy_{name}_{key}': p[f'{law}_hy_{name}_{key}']
                for law in LAWS for name in REFERENCES for key in READOUTS}
    code, local, active = (panel[k] for k in ('code', 'local', 'masks_active'))
    fold, comp = panel['fold'], panel['component']
    check(code.shape == SHAPE and np.bincount(code.ravel()).tolist() == [981, 249, 54, 42]
          and panel['contact'].sum() == 4 and panel['stable'].shape == (len(SEEDS), *SHAPE)
          and np.unique(comp).tolist() == old['components'] and len(np.unique(comp)) == 11
          and np.array_equal(np.unique(fold), np.arange(4))
          and all(np.unique(fold[comp == i]).size == 1 for i in np.unique(comp)), 'F3 roster')
    check(local.shape == (*SHAPE, SIZE) and active.dtype == bool
          and active.shape == (SHAPE[0], SIZE) and np.isin(local, [-1, 0, 1]).all()
          and not ((local >= 0) & ~active[:, None]).any()
          and (local == 1).any(-1).sum() == 90
          and not ((local == 1).any(-1) & (code < 2)).any(), 'local witness roster')
    return pin, train, panel, refs, old


def field(value, name, shape, dtype=np.float32):
    check(value.dtype == dtype and value.shape == shape and np.isfinite(value).all(),
          'prediction field '+name)


def validate(row, fold):
    for key, shape in [('support', (*SHAPE, SIZE)), ('activity', SHAPE),
                       ('motion', (SHAPE[0], 3, SIZE, 3))]:
        field(row[key], key, shape)
    for key in ('weight', 'bias'):
        field(row[key], key, SHAPE[:1], np.float64)
        check(all(np.unique(row[key][fold == k]).size == 1 for k in np.unique(fold)),
              'inconsistent fold '+key)
    check((row['weight'] >= 0).all(), 'nonmonotone calibration')
    for key in ('support', 'activity'):
        check(((row[key] >= 0) & (row[key] <= 1)).all(), key+' range')
    replay = cs.ws.readout(0., row['support'].max(-1), row['weight'], row['bias'])
    error = np.max(np.abs(replay-row['activity']))
    check(error <= 1.e-6, 'activity replay')
    return float(error)


def intervene(row, panel):
    """Change the support before taking its maximum. Unknown sites stay in removed."""
    q, local = row['support'], panel['local']
    active = panel['masks_active'][:, None]
    masks = dict(only=local == 1, removed=local != 1, separated=local == 0,
                 removed_separated=local != 0, nonmember=~active,
                 removed_nonmember=active, unresolved=active & (local < 0))
    full = q.max(-1)
    peaks = {k: q.max(-1, where=mask, initial=0.) for k, mask in masks.items()}
    peaks['empty'] = np.zeros_like(full)
    result = dict(risk=row['activity'].astype(float))
    for key, peak in peaks.items():
        replay = cs.ws.readout(0., peak, row['weight'], row['bias'])
        # A mask retaining the peak must preserve even borderline archived decisions.
        result[key] = np.where(peak == full, result['risk'], replay.astype(np.float32))
    return result


def read_arm(fit, train, arm, panel):
    fold = panel['fold']
    predictions = {m: [] for m in MODES}
    sources = []
    errors = {m: [] for m in MODES}
    for seed in SEEDS:
        laws = []
        for k in range(4):
            tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            ck = cs.witness_edit.checkpoint(fit, train, f'{arm}_{seed}_{k}', tr, te)
            check((ck['arm'], ck['seed'], ck['fold']) == (arm, seed, k), 'checkpoint split')
            laws.append(ck['laws'])
        with cs.ws.draw.check_npz(fit, train, arm, seed) as z:
            sources.append(z['source'])
            field(sources[-1], 'source', (SHAPE[0], SIZE))
            for mode in MODES:
                row = {k: z[mode+'_'+k] for k in ('support', 'activity', 'motion', 'weight', 'bias')}
                errors[mode].append(validate(row, fold))
                for k, calibration in enumerate(laws):
                    law = calibration[mode]
                    check((row['weight'][fold == k] == float(law['weight'][0, 0])).all()
                          and (row['bias'][fold == k] == float(law['bias'][0])).all(),
                          'changed checkpoint calibration')
                row.pop('motion')
                predictions[mode].append(row)
    return predictions, errors, np.stack(sources)


def ranks(rows, name, panel, cases):
    support = [row['support'] for row in rows]
    picks = [signature_score.nominations(q)['picks'] for q in support]
    mean = signature_score.nominations(np.mean(support, axis=0, dtype=float))['picks']
    cases[name+'_picks'], cases[name+'_mean_picks'] = np.stack(picks), mean
    positive = panel['local'] == 1
    return [signature_score.first_hit(positive, p) for p in (*picks, mean)]


def measurements(panel, row, ref, activity, rank):
    values = prior.metrics(panel, row, ref, activity)
    active = panel['code'] == 2
    alarm = row['risk'] >= cs.ms.THRESHOLD
    for key in ('separated', 'removed_separated', 'nonmember', 'removed_nonmember', 'unresolved'):
        values['active_'+key+'_alarm'] = np.where(active)[0], row[key][active] >= cs.ms.THRESHOLD
    for name, mask in [('physical', (panel['local'] == 1).any(-1)), ('active', active)]:
        if activity and name == 'physical':
            continue
        h = np.where(mask)[0]
        for n in (1, 4):
            hit = (rank > 0) & (rank <= n)
            values[f'{name}_hit{n}'] = h, hit[mask]
            values[f'{name}_joint{n}'] = h, (hit & alarm)[mask]
    return values


def select(rows, i):
    return {k: v.mean(0) if TAGS[i] == 'mean' else v[i] for k, v in rows.items()}


def summarize(values, component, counts, law):
    totals = curve_score.component_sums(values, component)
    stat, denom, _ = curve_score.summarize(totals)
    check(counts.setdefault(law, denom) == denom, 'matched denominators')
    return {k: stat[k] for k in ('micro', 'macro')}


def controls(panel, cases, old):
    """Recompute the M15d reference units and check each published micro score."""
    units, report = {}, {}
    for law in LAWS:
        report[law] = {}
        for name in REFERENCES:
            rows = {k: cases[f'{law}_hy_{name}_{k}'] for k in READOUTS}
            report[law][name] = {}
            for i, tag in enumerate(TAGS):
                base = cases[f'{law}_hy_repeat_risk']
                ref = base.mean(0) if tag == 'mean' else base[i]
                values = prior.metrics(panel, select(rows, i), ref, law == 'activity')
                check(summarize(values, panel['component'], {}, law)['micro']
                      == old['methods'][law]['hy'][name][tag]['micro'], 'M15d replay')
                report[law][name][tag] = old['methods'][law]['hy'][name][tag]['micro']
                units[law, name, tag] = {k: values[k] for k in prior.PAIRED if k in values}
    return units, report


def main(out, fit, claims, static, pairs):
    pin, train, panel, refs, old = inputs(out, fit, claims, static, pairs)
    component = panel['component']
    cases = {**panel, **refs}
    units, baseline = controls(panel, cases, old)
    counts, errors = {}, {}
    methods, paired = ({law: {} for law in LAWS} for _ in range(2))
    for arm in ARMS:
        predictions, errors[arm], sources = read_arm(fit, train, arm, panel)
        check(np.array_equal(cases.setdefault('source', sources), sources), 'changed source prior')
        for mode, rows in predictions.items():
            name = f'{arm}_{mode}'
            rank = ranks(rows, name, panel, cases)
            seed_rows = [intervene(r, panel) for r in rows]
            active = {k: np.stack([r[k] for r in seed_rows]) for k in seed_rows[0]}
            for law in LAWS:
                methods[law].setdefault(arm, {})[mode] = {}
                f = panel['stable'] if law == 'stable' else 0.
                raw = {k: f+(1.-f)*v for k, v in active.items()}
                cases.update({f'{law}_{name}_{k}': v for k, v in raw.items()})
                for i, tag in enumerate(TAGS):
                    base = refs[f'{law}_hy_repeat_risk']
                    ref = base.mean(0) if tag == 'mean' else base[i]
                    values = measurements(panel, select(raw, i), ref, law == 'activity', rank[i])
                    stat = summarize(values, component, counts, law)
                    methods[law][arm][mode][tag] = stat
                    units[law, name, tag] = {k: values[k] for k in prior.PAIRED if k in values}
                print(law, name, stat['micro'], flush=True)
    for law in LAWS:
        check(all(counts[law][key] == v for key, v in old['denominators'][law].items()),
              'M15d denominators')
        for control in (*REFERENCES, *ABLATIONS):
            paired[law][control] = {tag: cs.paired(units[law, 'hy_rigid', tag],
                                                  units[law, control, tag], component)
                                    for tag in TAGS}
    files = {'cases.npz': cs.ws.signature_targets.save(out, 'cases.npz', **cases)}
    report = dict(pin=old['pin'], order=old['order'], train=pin, claims=prior.CLAIMS,
                  static=prior.STATIC, pairs=PAIRS, script=digest(Path(__file__)), files=files,
                  arms=ARMS, modes=MODES, seeds=SEEDS, components=np.unique(component).tolist(),
                  threshold=cs.ms.THRESHOLD, methods=methods, paired=paired, denominators=counts,
                  controls=baseline, replay_max_error=errors,
                  scope='F3 development OOF. No execution. Only done.json is public.',
                  scoring='Stable combines per-seed fixed and activity forecasts before averaging. '
                  'Activity restricted to true fixed-negative endpoints. Positive support ranked '
                  'by mass then site index, mean support for mean ranks. Physical requires a '
                  'certified penetrating site, active covers all active-only dangers, joint adds '
                  'alarm. Only keeps penetrating sites, removed clears them, separated keeps '
                  'separated sites. Nonmember is outside the active source and unresolved is '
                  'inside without a certificate. Empty retains the fold intercept. Decisive '
                  'requires full and only alarms with removed quiet. Gained requires HY repeat '
                  'quiet. Offline sensitivity only. Micro counts except mean Brier. Macro means '
                  'over supported components. Paired HY rigid versus each named control, gain '
                  'and loss count matched units, macro_delta is raw change. Arrays follow '
                  'component order, replay errors follow seed order.')
    with (out/'done.json').open('x') as fp:
        json.dump(report, fp, allow_nan=False, separators=(',', ':'))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

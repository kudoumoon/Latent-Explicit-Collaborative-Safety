"""M13c. F3 development OOF scoring. OUT MODEL SITE TARGET PREP CLOCK.

Only done.json is public. The earlier-frame choice is a sampled depth
centre, independent of the current-frame nomination and its physical label.
"""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations import score
from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from experiments.E4_68L_evidence import dual
from . import curve_score as cs, material_score as ms, probe_edit, ray_motion, ray_score
from . import signature_fit, signature_score as ss, signature_targets, wide, wide_score, witness_score
from .curve_fit import pinned

ARMS = ('geometry', 'rgb', 'hy', 'shifted', 'centre')
TIMES = (24, 36)
PAIRED = ('miss', 'active_miss', 'fixed_miss', 'dual_miss', 'false_free', 'false_contact',
          'swap_win', 'swap_both', 'alt_both', 'original_swap_both', 'swap_contrast_joint4',
          'physical_hit4', 'physical_joint4', 'release_keep', 'brier',
          'normal24_mae_m', 'normal36_mae_m')


def inputs(out, model, site, target, prep, clock):
    pin = pinned(out, model)
    check(pinned(out, site) == probe_edit.SITE and pinned(out, clock) == ray_score.CLOCK,
          'physical references')
    meta, info, teacher = [json.loads((p/'done.json').read_bytes()) for p in (model, site, clock)]
    expected = dict(architecture='NormalMatch', arms=list(ARMS), seeds=list(ms.SEEDS),
                    group=wide.GROUP, dataset=wide.DATA, public=witness_score.PUBLIC,
                    parent=signature_fit.PARENT, clock=ray_score.CLOCK, site=probe_edit.SITE,
                    steps=wide.STEPS, fixed_from=cs.FIXED_FROM, target=wide.TARGET,
                    owners=wide.OWNERS, cache=signature_fit.CACHE)
    check(all(meta[k] == v for k, v in expected.items())
          and digest(site/'sites.npz') == info['files']['sites.npz']
          and digest(prep/'public.npz') == witness_score.PUBLIC
          and digest(target) == wide.TARGET, 'input editions')
    with np.load(site/'sites.npz') as z:
        panel = {k: z[k] for k in ('component', 'fold', 'code', 'contact', 'masks_active')}
        panel['local'] = signature_targets.target(panel['masks_active'], z['lower_m'], z['upper_m'])
        swap = z['swap']
    with np.load(prep/'public.npz') as z:
        v = ray_motion.estimate(z)
        action = z['action']
    truth = ms.material_truth(clock/'material.npz', teacher, v.valid, v.point)
    mask = truth['mask']
    check(np.array_equal(mask, panel['masks_active']) and v.normal_valid[mask].all(),
          'active material alignment')
    # True past positions may be occluded. Score motion on the current grid
    # without selecting past points by visibility or the learned address.
    panel['normal_truth'] = np.einsum('kti,ki->kt', truth['displacement'][:, :2], v.normal[mask])
    panel['normal_reference'] = np.einsum('btsi,bsi->bts', v.motion['ray'][:, :2], v.normal)
    panel['normal_valid'] = v.mask['normal']
    with np.load(target) as z:
        labels = score.labels(z)
    code = panel['code']
    panel['aux'] = labels['aux']
    check(np.array_equal(code > 0, labels['y']) and np.array_equal(panel['contact'], labels['contact'])
          and np.bincount(code.ravel()).tolist() == [981, 249, 54, 42]
          and labels['contact'].sum() == 4 and (labels['aux'] == 1).any(-1).sum() == 95,
          'source census')
    roles = [np.where(state, 'BLOCK', 'FREE') for state in (code % 2, code >= 2)]
    pairs = cs.roster(action, code, dual.enumerate_cases(*roles, action), panel['component'])
    check(np.array_equal(pairs['swap'], swap) and len(swap) == 90 and len(pairs['alt']) == 208,
          'pair roster')
    return pin, meta, panel, pairs


def motion(path, arm, panel):
    with np.load(path) as z:
        delta, choice, valid = (z[k] for k in ('delta', 'choice', 'valid'))
    shape = panel['masks_active'].shape
    check(delta.shape == choice.shape == (shape[0], 2, shape[1])
          and delta.dtype == np.float32 and np.isfinite(delta).all()
          and choice.dtype == np.int16 and ((choice >= -1) & (choice < shape[1])).all()
          and valid.shape == shape and valid.dtype == bool
          and np.array_equal(valid, panel['normal_valid']), 'motion fields')
    if arm == 'centre':
        check(np.allclose(delta.swapaxes(1, 2)[valid], panel['normal_reference'].swapaxes(1, 2)[valid],
                          atol=1.e-6, rtol=1.e-5), 'centre normal reference')
    return delta, choice, valid


def predictions(folder, meta, arm, frozen, panel):
    """Reuse M11 state, hash and frozen-identity checks. Never average addresses."""
    deltas = []
    for seed, row in ss.predictions(folder, meta, arm, frozen):
        if arm == 'geometry':
            check(np.array_equal(row['fixed_law_risk'], row['risk']), 'geometry calibration')
        if seed == 'mean':
            row['delta'] = np.mean(deltas, axis=0, dtype=float)
        else:
            delta, choice, valid = motion(folder/f'{arm}_{seed}.npz', arm, panel)
            check(np.array_equal(frozen.setdefault('valid', valid), valid), 'changed valid centres')
            check(not row['support'].swapaxes(1, 2)[~valid].any(), 'invalid centre nominated')
            deltas.append(delta)
            row.update(delta=delta, choice=choice)
        yield seed, row


def motion_values(panel, valid, delta):
    mask = panel['masks_active']
    rows = np.where(mask)[0]
    use = valid[mask]
    error = np.abs(delta.swapaxes(1, 2)[mask] - panel['normal_truth'])
    values = {'normal_missing': (rows, ~use)}
    for t, frame in enumerate(TIMES):
        values[f'normal{frame}_mae_m'] = rows[use], error[use, t]
    return values


def address_counts(choice, mask):
    """Describe the first retrieved *cell*. No G4 pixel labels enter this score."""
    site = np.where(mask)[1]
    result = {}
    for t, frame in enumerate(TIMES):
        pick = choice[:, t][mask]
        result[str(frame)] = dict(n=len(site), missing=int((pick < 0).sum()),
                                  same=int((pick == site).sum()),
                                  moved=int(((pick >= 0) & (pick != site)).sum()))
    return result


def main(out, model, site, target, prep, clock):
    pin, meta, panel, pairs = inputs(out, model, site, target, prep, clock)
    component = panel['component']
    cases = dict(**panel, **pairs)
    frozen, details, changes, reference, addresses = {}, {}, {}, {}, {}
    methods, shared, paired, controls, denom = {}, {}, {}, {}, {}
    for arm in ('hy', *(a for a in ARMS if a != 'hy')):
        for seed, row in predictions(model, meta, arm, frozen, panel):
            tag = arm+'_'+seed
            fields = ss.evidence(panel, pairs, row.pop('support'))
            cases.update({tag+'_'+k: v for k, v in {**fields, **row}.items()})
            if 'choice' in row:
                addresses[tag] = address_counts(row['choice'], panel['masks_active'])
            errors = motion_values(panel, frozen['valid'], row['delta'])
            for law, table, diffs in [('risk', methods, paired),
                                      ('fixed_law_risk', shared, controls)]:
                key = tag+'_'+law
                values = ss.measurements(panel, pairs, row[law], fields)
                values.update(errors)
                totals = cs.component_sums(values, component)
                stat, counts, details[key] = cs.summarize(totals)
                check(denom.setdefault(law, counts) == counts, 'changed denominators')
                stat['swap_success'] = ms.swap_success(pairs, values['swap_both'][1], component)
                table.setdefault(arm, {})[seed] = stat
                units = {k: values[k] for k in PAIRED}
                grouped = {k: totals[k] for k in PAIRED}
                if arm == 'hy':
                    reference[law, seed] = units, grouped
                else:
                    new, current = reference[law, seed]
                    diff, changes[key] = ms.paired(new, units, current, grouped, component)
                    diffs.setdefault(arm, {})[seed] = diff
        print(arm, methods[arm]['mean']['micro'], flush=True)
    cases['valid'] = frozen['valid']
    files = wide_score.save_private(out, dict(ids=np.unique(component).tolist(), measurements=details),
                                    changes, cases)
    seal(out, train=pin, site=probe_edit.SITE, clock=ray_score.CLOCK, public=witness_score.PUBLIC,
         target=wide.TARGET, script=digest(Path(__file__)), files=files, seeds=ms.SEEDS, arms=ARMS,
         threshold=ms.THRESHOLD, methods=methods, fixed_law=shared, paired=paired,
         fixed_law_paired=controls, denominators=denom, addresses=addresses,
         scope='F3 development OOF. No execution. Only done.json is public.',
         scoring='Mean probabilities before threshold, mean support before positive-only ranking, '
         'mean signed displacement before MAE on valid active sites in metres. Physical hits use '
         'certified penetration at the current centre. Contrast also requires certified separation '
         'at that centre on the legal side. Joint requires hit and alarm or both swap decisions. '
         'Historical addresses are per-seed weight maxima. They need not yield the median '
         'displacement or establish material identity. '
         'Fixed law uses geometry calibration. Paired is HY minus each control. Leave-one ranges '
         'omit one supported component at a time from macro averages without refitting.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

"""M11b. F3 out-of-fold signature scoring. OUT MODEL SITE TARGET PREP.

Pin MODEL and SITE receipts in OUT/dependencies. Only done.json may be shared.
"""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations import score
from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from experiments.E4_68L_evidence import dual
from . import curve_score as cs, material_score as ms, probe_edit, probe_score as ps
from . import signature_fit, signature_targets, wide, wide_score, witness_score
from .curve_fit import pinned

ARMS = ('signature', 'geometry', 'misplaced', 'broadcast', 'prior', 'pure',
        'original', 'uniform', 'map', 'redirect', 'static', 'normal')
SEEDS = ms.SEEDS


def inputs(out, model, site, target, prep, *, joint=False):
    pin = pinned(out, model)
    check(pinned(out, site) == probe_edit.SITE, 'site receipt')
    meta = json.loads((model/'done.json').read_bytes())
    info = json.loads((site/'done.json').read_bytes())
    arms = signature_fit.JOINT_ARMS if joint else ARMS
    version = 'JointSignature' if joint else 'Signature'
    check(meta['architecture'] == version and meta['arms'] == list(arms)
          and meta['trained'] == list(signature_fit.JOINT_TRAIN if joint else signature_fit.TRAIN)
          and meta['labels'] == signature_fit.LABELS and meta['parent'] == signature_fit.PARENT
          and meta['group'] == wide.GROUP and meta['dataset'] == wide.DATA
          and meta['fixed_from'] == cs.FIXED_FROM and meta['steps'] == wide.STEPS
          and meta['seeds'] == list(SEEDS) and meta['site'] == probe_edit.SITE
          and meta['target'] == wide.TARGET == digest(target)
          and meta['public'] == witness_score.PUBLIC == digest(prep/'public.npz')
          and info['files']['sites.npz'] == digest(site/'sites.npz'), 'editions')
    with np.load(site/'sites.npz') as z:
        panel = {k:z[k] for k in ('component', 'fold', 'code', 'contact', 'masks_active')}
        panel['local'] = signature_targets.target(panel['masks_active'], z['lower_m'], z['upper_m'])
        swap = z['swap']
    with np.load(target) as z:
        labels = score.labels(z)
    with np.load(prep/'public.npz') as z:
        action = z['action']
    code, contact = panel['code'], panel['contact']
    check(np.array_equal(code > 0, labels['y']) and np.array_equal(contact, labels['contact'])
          and np.bincount(code.ravel()).tolist() == [981,249,54,42] and contact.sum() == 4,
          'source labels')
    # Only BLOCK versus non-BLOCK enters the release and dual-source roster.
    roles = [np.where(mask, 'BLOCK', 'FREE') for mask in (code % 2, code >= 2)]
    sets = dual.enumerate_cases(*roles, action)
    pairs = cs.roster(action, code, sets, panel['component'])
    check(np.array_equal(pairs['swap'], swap) and
          [len(pairs[k]) for k in ('swap','alt','release')] == [90,208,18], 'pair roster')
    panel['aux'] = labels['aux']
    check((panel['aux'] == 1).any(-1).sum() == 95, 'sampled truth')
    return pin, meta, panel, pairs


def validate(row):
    for name in ('support', 'state', 'risk', 'active', 'fixed_law_risk'):
        check(((row[name] >= 0) & (row[name] <= 1)).all(), name+' out of range')
    p = row['state'].astype(float)
    fixed = ms.probability(row['fixed'])
    close = lambda x, y: np.allclose(x, y, rtol=0, atol=1.e-6)
    check(close(p.sum(-1), 1.) and close(1-p[...,0], row['risk'])
          and close(p[...,2]+p[...,3], row['active']) and close(p[...,1]+p[...,3], fixed)
          and (row['fixed_law_risk']+1.e-6 >= fixed).all()
          and np.allclose(fixed, fixed[::3].repeat(3,0), rtol=0, atol=1.e-5),
          'state or fixed marginal')


def predictions(folder, meta, arm, frozen):
    shapes = dict(support=(*score.SHAPE, score.SIZE), fixed=score.SHAPE,
                  active=score.SHAPE, risk=score.SHAPE, state=(*score.SHAPE,4),
                  fixed_law_risk=score.SHAPE, source=(score.SHAPE[0],score.SIZE))
    total = {}
    for seed in SEEDS:
        name = f'{arm}_{seed}.npz'
        check(digest(folder/name) == meta['files'][name], name+' hash')
        with np.load(folder/name) as z:
            row = {k:z[k] for k in shapes}
        check(all(v.shape == shapes[k] and v.dtype == np.float32 and np.isfinite(v).all()
                  for k,v in row.items()), name+' prediction fields')
        validate(row)
        if arm == 'signature':
            check(np.array_equal(row['fixed_law_risk'], row['risk']), 'shared-law reference')
        for key in ('fixed', 'source'):
            if key == 'source' and arm == 'pure':
                continue
            check(np.array_equal(frozen.setdefault((key,seed), row[key]), row[key]),
                  name+' changed '+key)
        row['source'] = ms.probability(row['source'])
        row['fixed_prob'] = ms.probability(row.pop('fixed'))
        row['peak'] = row['support'].max(-1)
        for k,v in row.items():
            if k not in total:
                total[k] = np.zeros_like(v, dtype=float)
            total[k] += v
        yield str(seed), row
    yield 'mean', {k:v/len(SEEDS) for k,v in total.items()}


def nominations(q):
    """Score ties by ascending site index. Never nominate a zero-mass address."""
    check(q.ndim == 3 and q.shape[-1] >= 4 and np.isfinite(q).all()
          and (q >= 0).all() and (q <= 1).all(), 'invalid mass')
    idx = score.top_four(q)
    mass = np.take_along_axis(q, idx, -1)
    top, fourth = mass[...,0], mass[...,3]
    n_top = (q == top[...,None]).sum(-1)*(top > 0)
    n_fourth = (q == fourth[...,None]).sum(-1)*(fourth > 0)
    boundary = (fourth > 0) & (n_fourth > (mass == fourth[...,None]).sum(-1))
    return dict(picks=np.where(mass > 0, idx, -1), mass=mass, top_count=n_top,
                fourth_count=n_fourth, boundary_tie=boundary, positive=(q > 0).sum(-1))


def first_hit(mask, picks):
    """A -1 slot denotes no request, including when the last site is positive."""
    found = (picks >= 0) & np.take_along_axis(mask, picks.clip(min=0), -1)
    return np.where(found.any(-1), found.argmax(-1)+1, 0)


def conditional(values):
    """View the annotated subset with an actual nomination without changing the main roster."""
    result = {}
    for key, label in [('', 'sync'), ('physical_', 'physical')]:
        _, supported = values[key+'supported']
        n = int(supported.sum())
        hits = int(values[key+'hit4'][1][supported].sum())
        joint = int(values[key+'joint4'][1][supported].sum())
        result[label] = dict(available=len(supported), nominated=n, hit4=hits, joint4=joint,
                             hit_rate=hits/n if n else None, joint_rate=joint/n if n else None)
    return result


def evidence(panel, pairs, q):
    h, a, j, b = pairs['swap'].T
    fields = nominations(q)
    picks = fields['picks']
    sync, physical = panel['aux'] == 1, panel['local'] == 1
    fields['rank'] = first_hit(sync, picks)
    fields['physical_rank'] = first_hit(physical, picks)
    # Require the same measured centre to be certified clear on the legal side.
    contrast = physical[h,a] & (panel['local'][j,b] == 0)
    fields['contrast_rank'] = first_hit(contrast, picks[h,a])
    return fields


def measurements(panel, pairs, risk, fields):
    code = panel['code']
    alarm = risk >= ms.THRESHOLD
    values = ps.compare(code, panel, pairs, risk)
    h, a, j, b = pairs['swap'].T
    left, right = alarm[h,a], alarm[j,b]
    both = left & ~right
    values.update(swap_quiet=(h, ~left & ~right), swap_double=(h, left & right),
                  swap_reversed=(h, ~left & right))
    rows = np.indices(code.shape)[0].ravel()
    for name, event in [('zero', fields['positive'] == 0),
                        ('top_tie', fields['top_count'] > 1),
                        ('boundary_tie', fields['boundary_tie'])]:
        values[name] = rows, event.ravel()
        values['swap_'+name] = h, event[h,a]
    for prefix, truth in [('', panel['aux']), ('physical_', panel['local'])]:
        available = (truth == 1).any(-1)
        histories = np.where(available)[0]
        rank = fields[prefix+'rank']
        values[prefix+'supported'] = histories, fields['positive'][available] > 0
        for n in (1,4):
            hit = (rank > 0) & (rank <= n)
            values[prefix+f'hit{n}'] = histories, hit[available]
            values[prefix+f'joint{n}'] = histories, (hit & alarm)[available]
        values['swap_'+prefix+'hit4'] = h, hit[h,a]
        values['swap_'+prefix+'joint4'] = h, both & hit[h,a]
    contrast = fields['contrast_rank'] > 0
    values['swap_contrast_hit4'] = h, contrast
    values['swap_contrast_joint4'] = h, both & contrast
    for key in ('swap_both','swap_win','swap_hit4','swap_joint4','swap_physical_joint4'):
        values['original_'+key] = h[a == 0], values[key][1][a == 0]
    return values


def main(out, model, site, target, prep):
    pin, meta, panel, pairs = inputs(out, model, site, target, prep)
    component = panel['component']
    cases = dict(**panel, **pairs)
    frozen, reference, details, changes = {}, {}, {}, {}
    methods, fixed_law, paired, controls, denominators = {}, {}, {}, {}, {}
    for arm in ARMS:
        for seed, row in predictions(model, meta, arm, frozen):
            tag = f'{arm}_{seed}'
            fields = evidence(panel, pairs, row.pop('support'))
            cases.update({tag+'_'+k:v for k,v in {**row, **fields}.items()})
            for name, table, diffs in [('risk', methods, paired),
                                       ('fixed_law_risk', fixed_law, controls)]:
                values = measurements(panel, pairs, row[name], fields)
                if name == 'risk':
                    values.update(ps.ordering(row['peak'], pairs))
                    error = row['active'].astype(float)-(panel['code'] >= 2)
                    values['active_brier'] = np.indices(error.shape)[0].ravel(), error.ravel()**2
                totals = cs.component_sums(values, component)
                key = tag+'_'+name
                stat, counts, details[key] = cs.summarize(totals)
                check(denominators.setdefault(name, counts) == counts, 'unmatched units')
                stat['swap_success'] = ms.swap_success(pairs, values['swap_both'][1], component)
                stat['conditional'] = conditional(values)
                table.setdefault(arm, {})[seed] = stat
                if arm == 'signature':
                    reference[name,seed] = values, totals
                else:
                    new, current = reference[name,seed]
                    units = {k:v for k,v in new.items() if k not in ('zero','swap_zero')}
                    result, changes[key] = ms.paired(units, values, current, totals, component)
                    diffs.setdefault(arm, {})[seed] = result
            if seed == 'mean':
                print(arm, methods[arm][seed]['micro'], flush=True)
    for seed in SEEDS:
        cases[f'fixed_logit_{seed}'] = frozen['fixed',seed]
    files = wide_score.save_private(out, dict(ids=np.unique(component).tolist(), measurements=details),
                                    changes, cases)
    seal(out, train=pin, site=probe_edit.SITE, public=witness_score.PUBLIC, target=wide.TARGET,
         arms=ARMS, seeds=SEEDS, threshold=ms.THRESHOLD, files=files, script=digest(Path(__file__)),
         methods=methods, fixed_law=fixed_law, paired=paired, fixed_law_paired=controls,
         denominators=denominators,
         scope='F3 development OOF only. No execution. Only done.json is public.',
         scoring='Ensemble averages probabilities and per-seed maximum support. Nominations use '
         'mean site mass, stable address order, positive mass only. -1 marks empty slots. '
         'Top ties count positive maxima. Boundary ties straddle the fourth slot. '
         'Supported counts positive-mass cases among those with a known positive address. '
         'Unprefixed hit uses sampled synchronous positives, physical uses upper < -1 mm. '
         'Swap uses all 90 oriented pairs, including missing and zero support. Contrast requires '
         'lower > +1 mm at the same centre on the legal side. Joint requires hit and correct '
         'alarm, or both decisions for swaps. Fixed law uses signature calibration. '
         'Paired is signature minus control. Gain and loss count unit improvements and '
         'regressions. Leave-one omits a component from macro averages without refitting.')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

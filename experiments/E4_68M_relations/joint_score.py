"""M12. Matched M11 and M12 readouts. OUT MODEL SITE TARGET PREP OLD."""
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations.score import check, digest
from experiments.E4_68G_relations.feedback import seal
from . import signature_score as ss, signature_fit as sf, signature_edit as edit
from . import probe_edit as pe, site_edit as se, wide_score, curve_score as cs
from .signature_local import MODEL as BASE

UNITS = ('miss', 'active_miss', 'fixed_miss', 'dual_miss', 'false_free', 'false_contact',
         'alt_both', 'alt_win', 'swap_win', 'swap_both', 'original_swap_both',
         'swap_physical_joint4', 'physical_hit4', 'release_keep', 'brier')


def cross(peak, fixed, fold, pred, version, reference):
    """The signature calibration of M11b is fixed for all arms in the second table."""
    x = se.risk(peak[..., None], fixed, fold, reference)[..., 0]
    if version == 'old':
        pe.verify(x, pred)
    return x


def scores(model, meta, arm, fold, common, frozen, version):
    bags = []
    for seed in ss.SEEDS:
        row = pe.fields(model, meta, arm, seed, True)
        for key in ('fixed', 'source'):
            name = (key, seed, key == 'source' and arm == 'pure')
            check(np.array_equal(frozen.setdefault(name,row[key]),row[key]),
                  'different fixed margin or source membership')
        if arm == 'original':
            for key in ('support','risk'):
                check(np.array_equal(frozen.setdefault(('original', key, seed),row[key]),row[key]),
                      'frozen original arm changed')
        x = cross(row['support'].max(-1),row['fixed'],fold,row['old_law'],version,common[seed])
        chunk = dict(own=row['risk'], common=x, support=row['support'])
        bags.append(chunk)
        # The caller removes the large support field from its own dictionary.
        yield str(seed), chunk.copy()
    yield 'mean', {name:np.mean([b[name] for b in bags], axis=0, dtype=float) for name in bags[0]}


def compare(u, ref, component):
    current, baseline = ({key:table[key] for key in UNITS} for table in (u,ref))
    return cs.paired(current, baseline, cs.component_sums(current, component),
                     cs.component_sums(baseline, component), component)


def main(out, model, site, target, prep, old):
    parent, early, panel, pairs = ss.inputs(out,old,site,target,prep)
    pin, late, newer, roster = ss.inputs(out,model,site,target,prep,joint=True)
    check(parent == BASE and all(np.array_equal(a[k], b[k])
          for a, b in ((panel, newer), (pairs, roster)) for k in a), 'panel mismatch')
    comp, fold = panel['component'], panel['fold']
    common = {s:edit.calibration(old,early,s,fold)['signature'] for s in ss.SEEDS}
    frozen, tables, diffs, detail, changes, units, den = {}, {}, {}, {}, {}, {}, {}
    cases = dict(code=panel['code'], component=comp, fold=fold, contact=panel['contact'], **pairs)
    for version, folder, meta in [('old',old,early), ('joint',model,late)]:
        for arm in sf.JOINT_ARMS:
            label = version+'_'+arm
            tables[label] = {}
            for seed, row in scores(folder,meta,arm,fold,common,frozen,version):
                key = label+'_'+seed
                fields = ss.evidence(panel,pairs,row.pop('support'))
                cases.update({key+'_'+k:v for k,v in {**fields,**row}.items()})
                tables[label][seed] = {}
                for law, p in row.items():
                    vals = ss.measurements(panel,pairs,p,fields)
                    sums = cs.component_sums(vals,comp)
                    stat, counts, detail[key+'_'+law] = cs.summarize(sums)
                    check(den.setdefault(law,counts) == counts,'mismatched denominators')
                    stat['swap_success'] = ss.ms.swap_success(pairs,vals['swap_both'][1],comp)
                    tables[label][seed][law] = stat
                    units[label,seed,law] = {k:vals[k] for k in UNITS}
    for arm in sf.JOINT_ARMS:
        for ref in (['old_'+arm] + (['joint_signature'] if arm != 'signature' else [])):
            left, right = ('joint_'+arm, ref) if ref.startswith('old') else (ref, 'joint_'+arm)
            name = left+'_vs_'+right
            diffs[name] = {}
            for s in (*map(str, ss.SEEDS), 'mean'):
                diffs[name][s] = {}
                for law in ('own','common'):
                    cmp, delta = compare(units[left,s,law],units[right,s,law],comp)
                    diffs[name][s][law] = cmp
                    changes[name+'_'+s+'_'+law] = delta
    for k, table in tables.items():
        print(k, {s:table['mean']['own']['micro'][s] for s in UNITS}, flush=True)
    files = wide_score.save_private(out, dict(ids=np.unique(comp).tolist(), measurements=detail),
                                    changes,cases)
    seal(out, files=files, model=pin, parent=parent, script=digest(Path(__file__)),
         seeds=ss.SEEDS, methods=tables, paired=diffs, denominators=den,
         scope='F3 development OOF, matched actions and fixed membership. Original hard path '
               'control must reproduce exactly. Common uses M11b signature calibration for all '
               'arms, including pure identity. Own uses each model calibration. Paired differences '
               'are left minus right. Probability means before threshold. No executed action.')


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))

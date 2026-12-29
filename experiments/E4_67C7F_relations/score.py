"""C7-F: independent development scoring of sealed risk and historical addresses."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C4_safety.head import HELD
from experiments.E4_67C4A_audit.run import MIRRORS, PANEL
from experiments.E4_67C7B_residual.predict import C4, USE, check, close, index, read, sha
from experiments.E4_67C7B_residual.score import prob, save
from experiments.E4_67C7D_support.score import aggregate, rank


REFERENCES = {'c4': 'joint', 'joint_hold': 'joint_hold'}
DENOMINATORS = dict(brier=759, BLOCK=139, FREE=617, CONTACT=3, rank=55,
                    supported_top=105, missing_alarm=34, fixed_miss=92, union=139,
                    original_BLOCK=8, original_FREE=14, original_CONTACT=1,
                    held_brier=184, held_top=56, held_rank=20,
                    remaining_brier=575, remaining_top=83, remaining_rank=35)
# C4-B published sums, recomputed here from the original sealed prediction arrays.
ANCHORS = dict(brier=(100.52169497165141, 99.07353660354994), BLOCK=(47, 44),
               FREE=(49, 36), CONTACT=(0, 0), top=(87, 86), rank=(28, 30),
               held_top=(30, 30), held_rank=(10, 10), union=(94, 92))


def predictions(p, old, n):
    """Append frozen C4 references in fixed order. Never use labels to choose a source."""
    risk, top, loc = p['risk'], p['top'], p['loc_score']
    mask = old['mask']
    check(mask.ndim == 2 and mask.dtype == bool and np.array_equal(mask.any(1), USE), 'C4 mask')
    check(risk.shape == top.shape == loc.shape == (34, n) and top.dtype.kind == 'i',
          'prediction layout')
    check(np.isnan(risk[1]).all() and np.isnan(loc[1]).all() and (top[1] == -1).all(), 'STOP')
    check(np.isfinite(loc[USE]).all() and ((risk[USE] >= 0) & (risk[USE] <= 1)).all(),
          'probabilities and local scores')
    check(((top[USE] >= 0) & (top[USE] < mask.shape[1])).all() and
          mask[np.flatnonzero(USE)[:, None], top[USE]].all(), 'historical address')
    for key in REFERENCES.values():
        z, s = old[key], old[key+'_source']
        check(z.shape == (34,) and np.isfinite(z[USE]).all() and np.isnan(z[1]), 'C4 logits')
        check(s.shape == mask.shape and np.isfinite(s[mask]).all() and
              np.isneginf(s[~mask]).all(), 'C4 source mask')
        r = np.full(34, np.nan)
        r[USE] = prob(z[USE])
        risk = np.column_stack((risk, r))
        top = np.column_stack((top, np.where(USE, s.argmax(1), -1)))
        loc = np.column_stack((loc, np.where(USE, s.max(1), np.nan)))
    return risk, top, loc


def per_history(i, g, readings, y, mask, records, metrics):
    risk, top, loc = readings
    labels, count = y['labels'], y['count']
    check(labels.shape == (34,) and labels[1] == 'FREE' and
          set(labels) <= {'BLOCK', 'FREE', 'CONTACT'} and count.shape == mask.shape
          and np.isfinite(count).all() and (count >= 0).all(), 'evaluation layout')
    support = count > 0
    witness = support.any(1)
    check(np.array_equal(witness, (support & mask).any(1)) and
          not witness[labels != 'BLOCK'].any(), 'witness availability')
    alarm = risk >= .5
    c4 = -len(REFERENCES)

    def add(key, j, values):
        row = (g, i, int(j), np.asarray(values, float))
        metrics[key].append(row)
        metrics[('held_' if j in HELD else 'remaining_')+key].append(row)
        if j == 0:
            metrics['original_'+key].append(row)

    for j in np.flatnonzero(USE):
        label = str(labels[j])
        block = label == 'BLOCK'
        err = (risk[j]-block)**2
        hit = support[j, top[j]]
        add('brier', j, err)
        add('brier_'+label, j, err)
        add(label, j, alarm[j])
        records.append(dict(i=i, g=g, j=int(j), label=label, held=j in HELD,
                            witness=bool(witness[j]), risk=risk[j].tolist(),
                            top=top[j].tolist(), loc_score=loc[j].tolist(),
                            hit=hit.astype(int).tolist(), alarm=alarm[j].astype(int).tolist()))
        if not block:
            continue
        union = hit | alarm[j]
        add('top', j, hit)
        add('both', j, hit & alarm[j])
        add('miss_hit', j, hit & ~alarm[j])
        add('union', j, union)
        add('supported_alarm' if witness[j] else 'missing_alarm', j, alarm[j])
        if witness[j]:
            add('supported_top', j, hit)
        if not alarm[j, c4]:
            add('fixed_miss', j, hit)
        if union[c4]:
            add('old_loss', j, ~union)
        else:
            add('old_rescue', j, union)
    for a, b in MIRRORS:
        if {labels[a], labels[b]} == {'BLOCK', 'FREE'}:
            if labels[b] == 'BLOCK':
                a, b = b, a
            check((a in HELD) == (b in HELD), 'mirror stratum')
            add('rank', a, rank(risk[a]-risk[b]))
            add('ties', a, risk[a] == risk[b])


def main(out, geom, pred, pin, job):
    ix, gi, ci = index(pred, pin), index(geom, PANEL), index(job, C4)
    dev = {i for i, r in gi.items() if r['split'] == 'dev'}
    check(ix['geom'] == PANEL and dev == set(ix['files']) == set(ci['predictions']) and
          len(dev) == 23 and len({gi[i]['group'] for i in dev}) == 11, 'sealed panel')
    names = ix['methods']
    check(isinstance(names, list) and names and names[0] == 'relation' and
          all(isinstance(m, str) and m for m in names) and len(set(names)) == len(names)
          and not set(names).intersection(REFERENCES), 'method names')
    methods = names + list(REFERENCES)
    records, metrics = [], defaultdict(list)
    for i, digest in ix['files'].items():
        p = read(pred, i+'.npz', digest)
        old = read(job, i+'.npz', ci['predictions'][i])
        readings = predictions(p, old, len(names))
        y = read(geom, i+'.eval.npz', gi[i]['evaluation'])
        per_history(i, gi[i]['group'], readings, y, old['mask'], records, metrics)
    for k, n in DENOMINATORS.items():
        check(len(metrics[k]) == n, 'panel denominator '+k)
    stats = {k: aggregate(values, methods, False) for k, values in metrics.items()}
    for k, totals in ANCHORS.items():
        close([stats[k][m]['total'] for m in REFERENCES], totals)
    for m in methods:
        close(stats['union'][m]['total'],
              94 + stats['old_rescue'][m]['total'] - stats['old_loss'][m]['total'])
    rows = {k: [[g, i, j, v.tolist()] for g, i, j, v in values] for k, values in metrics.items()}
    save(out, 'private.json', dict(records=records, methods={k: methods for k in rows}, rows=rows))
    save(out, 'summary.json', dict(pin=pin, geom=PANEL, c4=C4, methods=methods,
         private=sha(out/'private.json'), held=HELD, stats=stats,
         contrast='relation minus comparator, lower Brier is better',
         alarm_threshold=.5, mirror_tie=.5))
    print('verified', len(records), len(metrics), methods, flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:4]), sys.argv[4], Path(sys.argv[5]))

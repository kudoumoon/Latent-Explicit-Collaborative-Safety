"""Paired C5 prior scores on recorded sibling histories. No fitting or purchases."""
import numpy as np

from wms.safemove import require
from . import contrast


def paired_rows(name, model, ids, counts, truth):
    risk, site = model['risk'], model['site']
    require(risk.shape == contrast.SHAPE and site.shape == counts.shape and
            ((risk >= 0) & (risk <= 1)).all() and np.isfinite(site).all(), 'C5 prior scores')
    for layout, side in np.ndindex(24, 2):
        base = 7*layout
        move, color = base+5+side, base+3+side
        other = 1-side
        require(np.array_equal(truth[color], truth[base]) and
                np.array_equal(truth[move, other], truth[base, other]) and
                truth[move, side, 0] != 'PENETRATION' and
                truth[move, side, 1] == truth[move, side, 2] ==
                truth[base, side, 2] == 'PENETRATION', 'C5 sibling mismatch')
        i = move, side, 1
        best = int(site[i].argmax())
        before, after = risk[base, side, 1], risk[i]
        delta = after-before
        row = dict(model=name, layout=layout, family=layout//4, side=side,
                   static=base, move=move, color=color, static_truth_06=truth[base, side, 1],
                   move_truth_04=truth[move, side, 0], static_p_06=before, move_p_06=after,
                   delta=delta, tile=int(ids[move, side, best]), points=int(counts[i][best]))
        changes, flips = [], []
        for label, history, axis, lengths in (
                ('same', move, side, (0, 2)), ('opposite', move, other, (0, 1, 2)),
                ('color', color, side, (0, 1, 2))):
            for j in lengths:
                a, b = risk[base, axis, j], risk[history, axis, j]
                row[f'{label}_delta_0{4+2*j}'] = b-a
                changes.append(abs(b-a))
                flips.append((a >= .5) != (b >= .5))
        yield dict(row, increased=int(delta > 0), crossed_up=int(before < .5 <= after),
                   crossed_down=int(after < .5 <= before), control_flips=int(sum(flips)),
                   selective=int(delta > max(changes)), hit=int(row['points'] > 0))


def summarize(rows):
    return dict(n=len(rows), increased=sum(r['increased'] for r in rows),
                crossed_up=sum(r['crossed_up'] for r in rows),
                crossed_down=sum(r['crossed_down'] for r in rows),
                any_control_flip=sum(r['control_flips'] > 0 for r in rows),
                selective=sum(r['selective'] for r in rows), hit=sum(r['hit'] for r in rows),
                selective_hit=sum(r['selective']*r['hit'] for r in rows))


def run(out, models, ids, counts, truth):
    """Compare all 48 layout-side pairs, retaining the 12 already penetrating."""
    require(bool(models), 'no C5 models')
    truth, _ = contrast.validate(ids, counts, truth)
    rows = []
    summary = dict(models={}, scope=(
        'C5 prior scores, including V3 rejects. At 0.6 m, selective means the risk increase '
        'after a 0.14 m approach exceeds every absolute change on the same side at 0.4/0.8 m, '
        'the opposite side at all lengths and a same-side recolor at all lengths. Controls keep '
        'penetration status, allowing FREE to CONTACT. Flips use 0.5. Hit is offline top-site '
        'support after approach. Pairs share layouts and histories. Descriptive only.'))
    for name, model in models.items():
        pairs = list(paired_rows(name, model, ids, counts, truth))
        new = [r for r in pairs if r['static_truth_06'] != 'PENETRATION']
        already = [r for r in pairs if r['static_truth_06'] == 'PENETRATION']
        require((len(new), len(already)) == (36, 12), 'C5 approach denominators')
        summary['models'][name] = dict(new=summarize(new), already=summarize(already))
        rows.extend(pairs)
    return summary, {'placebo.csv': contrast.write(out/'placebo.csv', rows)}

"""Frozen H1 and reference G9, paired on identical points and warnings."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68G_relations.surface_points import geometry, swept, load_score_points
from experiments.E4_68G_relations.surface_risk import (labels, load_seals, read_service,
                                                       score, f, digest, seal, count)
from experiments.E4_68G_relations.compare import sensitivity
from .fit import ARMS, PUBLIC, TARGET, MAPPER, OBSERVATIONS
from .direction import direction_stats


def combine(rows):
    f.check(len(rows) == 13 and all(x['sign_n'] > 0 for x in rows), 'complete sign groups')
    totals = {key: sum(r[key] for r in rows) for key in
              ('n', 'ambiguous', 'sign_n', 'correct', 'wrong', 'ties')}
    f.check(totals['n']-totals['ambiguous'] == totals['sign_n'] ==
            totals['correct']+totals['wrong']+totals['ties'], 'point denominator')
    result = dict(**totals, raw=totals['correct']/totals['sign_n'])
    result['group_accuracy'] = [r['correct']/r['sign_n'] for r in rows]
    result['scene_accuracy'] = float(np.mean(result['group_accuracy']))
    for key in ('macro_correct', 'sign_loss', 'mae_mm'):
        values = [r[key] for r in rows]
        result[key] = float(np.mean(values))
        result['group_'+key] = values
    return result


def audit(folder):
    meta = json.loads((folder/'done.json').read_bytes())
    f.check(tuple(meta['modes']) == ARMS and meta['target'] == TARGET and meta['mapper'] == MAPPER
            and meta['service'] == OBSERVATIONS and meta['public'] == PUBLIC, 'edition')
    for name, sha in meta['files'].items():
        f.check(Path(name).name == name and digest(folder/name) == sha, 'artifact')
    return meta


def main(out, root, public, target, trained, mapped, observed, replies, original):
    meta = audit(trained)
    g9 = load_seals(original, public)
    actions, valid, centers, _, _, _ = geometry(public)
    ids, _ = read_service(observed)
    held = labels(target, replies, ids, mapped)
    first = 'surface_6801.npz'
    points = {}
    for fold in range(4):
        pack = load_score_points(root, fold, actions, valid, trained/first, meta['files'][first])
        f.check(set(pack) == set(range(fold, 13, 4)), 'held groups')
        points.update(pack)
    results = {}
    for stage, path, lock in [('H1', trained, meta), ('G9', original, g9)]:
        for arm in lock['modes']:
            tables, reports = [], {}
            for seed in lock['seeds']:
                with np.load(path/f'{arm}_{seed}.npz') as data:
                    tables.append({k: data[k] for k in ('risk', 'measured', 'motion')})
            forward = {key: np.mean([t[key] for t in tables], axis=0, dtype=float).astype(np.float32)
                       for key in ('risk', 'measured')}
            with np.load(path/f'{arm}.npz') as avg:
                f.check(all(np.array_equal(forward[k], avg[k]) for k in forward), 'seed mean drift')
            for seed, table in zip([*lock['seeds'], 'mean'], [*tables, forward], strict=True):
                reports[str(seed)] = dict(
                    risk=score(table['risk'], table['risk'], actions, held),
                    measured=score(table['measured'], table['risk'], actions, held),
                    delta=[], double=[])
            for g in range(13):
                s = slice(3*g, 3*g+3)
                distance = [swept(centers[s], actions[s], t['motion'][s]) for t in tables]
                for seed, value in zip([*lock['seeds'], 'mean'], [*distance, np.mean(distance, axis=0)],
                                       strict=True):
                    row = direction_stats(value, points[g])
                    for key in ('delta', 'double'):
                        reports[str(seed)][key].append(row[key])
            for r in reports.values():
                for key in ('delta', 'double'):
                    r[key] = combine(r[key])
            results[stage+'_'+arm] = reports
    main_arm = results['H1_surface']['mean']
    contrast = {k: dict(
        accuracy=sensitivity(main_arm['double']['group_accuracy'],
                             a['mean']['double']['group_accuracy']),
        nested=sensitivity(main_arm['double']['group_macro_correct'],
                             a['mean']['double']['group_macro_correct']),
        brier=sensitivity(main_arm['risk']['parents'], a['mean']['risk']['parents']))
        for k, a in results.items()}
    seal(out, trained=digest(trained/'done.json'), original=digest(original/'done.json'),
         target=TARGET, public=PUBLIC, methods=results, counts=count(held), contrast=contrast)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

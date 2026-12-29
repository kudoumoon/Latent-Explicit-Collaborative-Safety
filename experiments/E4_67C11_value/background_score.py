"""B6. Compare learned and analytic selection under unchanged physical tests."""
from pathlib import Path
import sys

import numpy as np
from wms.safemove import require
from .intake import digest, dump
from .background_replay import ranks, BRIDGE, METHODS, HEADS, check, _npz, _select, TRAIN
from .loc_metrics import summarize
from .pair_score import compare
from .bridge_score import scorecard, transition, EVAL

B4LOC = '39650d89d9be7695ad1372918d0a70da5db2ee1cf6f4d4d8a0e6e7497c7fcf2c'
B5 = 'cbe74ae13b050bd01c1a2988418dbcb46cef58ef54fc933b23e95cb6335247c3'


def forced(kind, scores, plan):
    if kind not in ('warp', 'mean', 'patch'):
        return None
    return int((np.take_along_axis(scores, plan, axis=1) == -1.).sum())


def summary(m, selected, variables, flags, groups, scenes):
    keys = list(selected)
    methods = {}
    for k, x in selected.items():
        top, plan = _select(x)
        tile = plan.reshape(90, 12, 12)
        row = summarize(x, m['mask'], m['ok'], groups, scenes, probabilities=False)
        if k == 'mask':
            require(row['top1'] <= 30, 'shared-background bound')
        row['forced'] = forced(k, x, plan)
        row['slots_recovered'] = int(np.take_along_axis(m['mask'], plan, axis=1)
                                     .reshape(90, 12, 12).any(2).sum())
        methods[k] = row
        if k in METHODS:
            require(np.array_equal(variables[k+'_indices'], tile[:, 4:, 0]), 'B5 nominations')
            row['reads'] = int(variables[k+'_reads'].sum())
            row['observed'] = int(variables[k+'_observed'].sum())
        row['deeper'] = int(flags[k].sum())
        row['histories'] = int(flags[k].any(1).sum())
    result = {}
    for target, mat in [('deeper', np.stack([flags[k] for k in keys], 1)),
                        ('first', np.stack([m['mask'][np.arange(90), v.argmax(1)][:, None]
                                           for v in selected.values()], 1)),
                        ('precision', np.stack([np.take_along_axis(m['mask'], _select(v)[1], axis=1)
                                                for v in selected.values()], 1))]:
        panel = mat.astype(int)
        result[target] = dict(mean=compare(panel, keys, scenes),
                              versus={h: compare(panel[:, [keys.index(h)]]-panel, keys, scenes)
                                      for h in HEADS})
    return dict(selection=methods, scenes=result)


def main(out, replay, pin, ranked, loc, b5, d3, evaluation, writer):
    info = check(replay, pin)
    require(info['d3'] == BRIDGE, 'B6 training')
    full = ranks(ranked, info['parent'])
    selected = {k: v[TRAIN:] for k, v in full.items()}
    source = check(loc, B4LOC)
    h = check(writer, source['writer'])
    require(digest(writer/'dev.npz') == h['dev'], 'B4 scores')
    with np.load(writer/'dev.npz', allow_pickle=False) as f:
        selected.update({k: f[k] for k in HEADS})
    require(digest(loc/'facts.npz') == source['facts'], 'B4 masks')
    with np.load(loc/'facts.npz', allow_pickle=False) as f:
        facts = {k: f[k] for k in ('mask', 'ok', 'groups', 'scene')}
    require(digest(b5/'blind.npz') == check(b5, B5)['blind'], 'B5 observations')
    with np.load(b5/'blind.npz', allow_pickle=False) as f:
        flags = {k: f['deeper'][:, f['order'].tolist().index(k)] for k in HEADS}
    require(digest(replay/'pairs.npz') == info['pairs'], 'B6 pairs')
    with np.load(replay/'pairs.npz', allow_pickle=False) as f:
        variables = dict(f)
    flags.update({k: variables[k+'_deeper'] for k in METHODS})
    results = summary(facts, selected, variables, flags, facts['groups'], facts['scene'])
    require(digest(replay/'scores.npz') == info['scores'] and
            digest(d3/'scores.npz') == check(d3, BRIDGE)['scores'], 'B6 estimates')
    with np.load(replay/'scores.npz', allow_pickle=False) as f:
        raw = dict(f)
    with np.load(d3/'scores.npz', allow_pickle=False) as f:
        require(np.array_equal(raw['G'], f['G']), 'B6 G')
        for arm in ('joint', 'binary'):
            for k in HEADS:
                name = arm+'_'+k
                raw[name] = raw['G']+f[name]
    r = _npz(evaluation/'evaluation.npz', check(evaluation, EVAL)['private'],
             ('ix', 'y', 'gate', 'scene'))
    scores = {k: x.ravel()[r['ix']] for k, x in raw.items()}
    args = (r['y'], r['gate'], r['scene'].tolist())
    results.update(metrics={k: scorecard(s, args) for k, s in scores.items()},
                   transitions={k: transition(s, scores['G'], *args) for k, s in scores.items()},
                   exchange={h: {k: transition(scores['joint_'+h], scores[h+'_'+k], *args)
                                 for k in METHODS} for h in HEADS})
    dump(out/'done.json', dict(parent=pin, reference=[B4LOC, B5, BRIDGE, EVAL],
                               summary=dump(out/'summary.json', results)))


if __name__ == '__main__':
    out, replay, pin, *folders = sys.argv[1:]
    main(Path(out), Path(replay), pin, *map(Path, folders))

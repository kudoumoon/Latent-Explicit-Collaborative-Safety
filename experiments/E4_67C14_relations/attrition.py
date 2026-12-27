"""C14-I2. Attribute candidate proof losses at a common verification budget."""
from pathlib import Path
import sys

import numpy as np

from wms.safemove import require
from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C11_value.panels import check
from experiments.E4_67C11_value.ray_extract import _npz
from experiments.E4_67C13_applicability.history_score import shifted, metrics, random_hits
from experiments.E4_67C13_applicability.interleave import compare
from . import outcomes, overlap, transport, targets

REFS = ('near_reveal', 'near', 'near__reveal')
FIELDS = ('in_view', 'patch_valid', 'positive', 'negative', 'near', 'score', 'valid')


def diagnosis(e, ids, proof, role, mover):
    """Separate positive mass, tie position and actual selection under near_reveal."""
    idx = np.arange(len(ids))[:, None]
    keep = np.zeros_like(e['valid'])
    keep[idx, ids] = True
    score = e['score']
    shape = (len(ids), 12, -1)
    cut = np.sort(-score.reshape(shape), axis=-1)
    boundary = -cut[:, :, 11]
    tie = cut[:, :, 11] == cut[:, :, 12]
    edge = (score.reshape(shape) == boundary[:, :, None]) & tie[:, :, None]
    masks = dict(in_view=e['in_view'], patch=e['patch_valid'], pos=e['positive'] > 0,
                 neg=e['negative'] > 0, positive_score=score > 0, selected=keep,
                 selected_positive=keep & (score > 0), selected_zero=keep & (score == 0),
                 boundary_tie=edge.reshape(score.shape), cut_off_tie=edge.reshape(score.shape) & ~keep)
    available = proof.any(-1)
    status = {k: (proof & v[:, None]).any(-1) for k, v in masks.items()}
    proxy = np.stack([(role == j).any(-1) for j in (0, 1)])
    status['moving_proxy'] = (mover & proxy[:, :, None]).any(0)
    status['available'] = available
    status['only_zero'] = status['selected'] & ~status['selected_positive']
    status['positive_lost'] = status['positive_score'] & ~status['selected']
    status['no_positive_lost'] = available & ~status['positive_score'] & ~status['selected']
    require(np.array_equal(available.astype(int), status['selected'].astype(int)
                           + status['positive_lost'] + status['no_positive_lost']), 'partition')
    return status, dict(zero=int((keep & (score == 0)).sum()), boundary_slots=int(tie.sum()),
                        invalid=int((keep & ~e['valid']).sum()))


def evaluate(plans, proof, e, use, roles, unit, scene):
    hits, valid, report = {}, {}, {}
    for k, ids in plans.items():
        require(ids.shape == (90, 144) and (np.diff(np.sort(ids, 1), axis=1) > 0).all()
                and (ids.reshape(90, 12, 12)//outcomes.CELLS == np.arange(12)[:, None]).all(), k)
        hits[k] = np.take_along_axis(proof, ids[:, None], axis=-1).any(-1)
        valid[k] = int(np.take_along_axis(e['valid'], ids, axis=1).sum())
    hits['grid'] = proof.any(-1)
    for name, mask in use.items():
        results = {}
        for k, y in hits.items():
            stat = metrics(y, mask, unit, scene)
            stat['roles'] = [int((mask & y & r).sum()) for r in roles]
            require(sum(stat['roles']) == stat['hits'], 'roles')
            stat['vs'] = {r: compare(y, hits[r], mask, unit, scene) for r in REFS if k != r}
            results[k] = stat
        expectation = random_hits(proof.reshape(90, 34, 12, -1).sum(-1))
        results['uniform_expectation'] = metrics(expectation, mask, unit, scene)
        report[name] = results
    return hits, valid, report


def main(out, slate, pin, join, jpin, scoring, target):
    im, hm = check(slate, pin), check(join, jpin)
    dm = check(scoring, hm['scoring'])
    require(im['old'] == dm['old'] == outcomes.G1 and dm['target'] == transport.A, 'versions')
    a = _npz(target/'dev.npz', check(target, transport.A)['dev']['data'], targets.FIELDS)
    d = overlap.private(scoring, dm, ('unit', 'scene', 'mask__absent', 'mask__BLOCK',
                                      'mask__matched_missing', 'mask__matched', 'ix', 'ids',
                                      'first__H'))
    h = overlap.private(join, hm, ('surface', 'moving', 'slate'))
    plans = _npz(slate/'plans.npz', im['plans'], im['methods'])
    e = _npz(slate/'evidence.npz', im['evidence'], FIELDS)
    require(np.array_equal(a['valid'], e['valid']) and np.array_equal(plans['near_reveal'], d['ids']),
            'measured slate registration')
    roles, _ = outcomes.proof_masks(a['proof'], a['role'], d['ids'])
    proof = np.unpackbits(a['proof'], axis=-1).astype(bool)
    require(np.array_equal(roles, h['surface']) and not h['moving'].all(0).any()
            and not (h['moving'].any(0) & roles.any(0) & ~(roles & h['moving']).any(0)).any(),
            'role overlap')
    use = dict(BLOCK=d['mask__BLOCK'], missing=d['mask__absent'], matched=d['mask__matched'],
               matched_missing=d['mask__matched_missing'])
    use['entered'] = use['missing'] & h['moving'].any(0)
    use['primary'] = use['missing'] & h['moving'][0]
    use['secondary'] = use['missing'] & h['moving'][1]
    require([int(m.sum()) for m in use.values()] == [228, 86, 111, 50, 30, 6, 24], 'population')
    groups = d['ix'][:, :, 0]//34
    for step in (1, 2):
        for k in ('H_1051', 'H_2027', 'near', 'near_reveal'):
            plans[f'peer{step}_'+k] = shifted(plans[k], groups, step)
    status, counts = diagnosis(e, d['ids'], proof, a['role'], h['moving'])
    status['at1_H'] = d['first__H'] == 1
    hits, valid, report = evaluate(plans, proof, e, use, roles, d['unit'], d['scene'])
    require(np.array_equal(h['slate'], hits['near_reveal'])
            and np.array_equal(h['slate'], status['selected']), 'slate')
    stages = {tag: {k: int((m & v).sum()) for k, v in status.items()} for tag, m in use.items()}
    with (out/'private.npz').open('xb') as f:
        np.savez_compressed(f, **{'stage__'+k: v for k, v in status.items()},
                            **{'hit__'+k: v for k, v in hits.items()}, **use)
    summary = dict(stages=stages, proposal=counts, measured=valid, coverage=report)
    dump(out/'done.json', dict(slate=pin, join=jpin, target=transport.A, scoring=hm['scoring'],
                               private=digest(out/'private.npz'),
                               summary=dump(out/'summary.json', summary)))


if __name__ == '__main__':
    main(*(v if i in (2, 4) else Path(v) for i, v in enumerate(sys.argv[1:])))

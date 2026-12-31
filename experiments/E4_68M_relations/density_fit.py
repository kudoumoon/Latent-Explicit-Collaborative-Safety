"""M16c OUT DATA GROUP PREP TARGET OWNERS IDENTITY LABELS CACHE CLOCK OLD_FIT."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from . import density, rigid_fit as base, rigid_field as rf
from .rigid_fit import f, sf, wide, witness_score, material_fit, TARGET, OWNERS

PARENT = '985ed6d8d82d0350b576db0aef4f0f19c7bacfcc12da66ef15269cd3bb9f12a2'


@torch.no_grad()
def predict(net, prior, obs, source, bank):
    def batch(ids):
        b = bank.batch(ids)
        available = obs.visibility[ids].any(-1)
        delta, vote = net.weights(obs, source, bank.xyz, ids)
        d0, w0 = density.prior_weights(prior, obs, source, ids)

        def motion(d, w):
            return rf.solve(b.xyz, d, w, available)
        old = motion(d0, w0)
        value = motion(delta, vote)
        stats = {key: getattr(value, key).cpu() for key in
                 ('rotation', 'past', 'effective', 'spectrum', 'residual', 'available')}
        stats.update(prior_effective=old.effective.cpu(), vote=vote.cpu(),
                     prior_vote=w0.double().cpu(), source=source[ids].cpu(),
                     prior_past=old.past.cpu(), prior_point=d0.cpu())
        paths = (value.inverse, value.point, value.mean, motion(delta, w0).inverse,
                 motion(d0, vote).inverse, old.inverse)
        for key, d in zip((*rf.MODES, 'match', 'trust', 'original'), paths, strict=True):
            valid = b.valid if key != 'point' else b.valid & available.all(1)
            if key in rf.MODES:
                stats[key+'_motion'] = d.cpu()
            stats[key+'_support'] = rf.support(b, source[ids], d, valid).cpu()
        return stats
    batches = [batch(np.arange(i, min(i+6, len(source)))) for i in range(0, len(source), 6)]
    return {k: torch.cat([r[k] for r in batches]) for k in batches[0]}


def check_replay(row, reference, te):
    errors = {}
    for key, ref in (('source','source'), ('prior_past','past'), ('prior_point','point_motion'),
                     ('prior_effective','effective'), ('original_support','rigid_support')):
        old, new = reference[ref][te], row[key].numpy()[te]
        errors[key] = float(np.max(np.abs(old-new)))
        f.check(np.array_equal(old, new), 'changed old '+key+' '+str(errors[key]))
    return errors


def main(out, data, group, prep, target, owners, identity, labels, cache, clock, old_fit):
    dev = base.setup()
    f.check(sf.curve.pinned(out, old_fit) == PARENT, 'M16a snapshot')
    meta = json.loads((old_fit/'done.json').read_bytes())
    parent, lab, _, masks, bank, obs = base.prepare(
        out, data, group, prep, identity, labels, cache, clock, dev)
    code = base.truth(target, owners)
    torch.cuda.empty_cache()
    files, summary, paired = {}, {}, {}
    for seed in f.SEEDS:
        seen = np.zeros(39, int)
        saved = {arm: {} for arm in rf.ARMS}
        for k, mask in enumerate(masks):
            tr, te = (np.flatnonzero(mask[key]) for key in ('core', 'test_core'))
            f.check(np.array_equal(np.sort(np.r_[tr, te]), np.arange(39)), 'fold split')
            source = base.source_prior(bank, identity, parent, tr, te, seed, k, dev)
            train = base.supervision(clock, labels, lab, bank, tr, k)
            for arm in rf.ARMS:
                tag = f'{arm}_{seed}_{k}'
                old = sf.witness_edit.checkpoint(old_fit, meta, tag, tr, te)
                f.check((old['arm'], old['seed'], old['fold']) == (arm, seed, k), 'old model')
                prior = rf.RigidField(arm).to(dev)
                prior.load_state_dict(old['state'], strict=True)
                prior.eval().requires_grad_(False)
                if (arm, k) not in paired:
                    paired[arm, k] = density.conditional_match(obs, tr, arm, train)
                match, path_m = paired[arm, k]
                weight, path_w = density.conditional_trust(obs, tr, arm, train[0], source, bank.xyz)
                model = density.Density(arm, match, weight)
                row = predict(model, prior, obs, source, bank)
                filename = f'{arm}_{seed}.npz'
                f.check(f.sha(old_fit/filename) == meta['files'][filename], 'old archive')
                with np.load(old_fit/filename) as archive:
                    replay = check_replay(row, archive, te)
                laws = base.collect(row, saved[arm], tr, te, code)
                sf.fit.nested.save(out, tag+'.pt', model, [path_m, path_w], tr, files, arm=arm,
                                   seed=seed, fold=k, test=te.tolist(), laws=laws)
                summary[tag] = dict(match=path_m[-1], trust=path_w[-1], replay=replay,
                                    min_effective=float(row['effective'][te].min()),
                                    mean_effective=float(row['effective'][te].mean()))
                print(tag, summary[tag], flush=True)
                del row, model
            seen[te] += 1
        f.check((seen == 1).all(), 'complete held folds')
        for arm, row in saved.items():
            f.check(all(np.isfinite(x).all() for x in row.values()), 'finite predictions')
            name = f'{arm}_{seed}.npz'
            with (out/name).open('xb') as fp:
                np.savez_compressed(fp, **row)
            files[name] = f.sha(out/name)
    base.seal(out, architecture='RigidField', estimator='Density', modes=rf.MODES, arms=rf.ARMS,
              seeds=f.SEEDS, labels=sf.LABELS, clock=material_fit.CLOCK, identity=sf.PARENT,
              cache=sf.CACHE, group=wide.GROUP, data=wide.DATA, public=witness_score.PUBLIC,
              target=TARGET, owners=OWNERS, reference=PARENT, reg=density.REG, max_iter=density.ITER,
              summary=summary, files=files, peak=torch.cuda.max_memory_allocated(),
              reserved=torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

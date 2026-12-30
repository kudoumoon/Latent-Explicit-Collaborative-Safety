"""K1. Fold-private relation tables on the F3 development panel, without scoring data."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_68G_relations.frozen import checkpoint, common_inputs
from experiments.E4_68G_relations.mapped import f, inputs, same_fold, setup
from experiments.E4_68J_evidence.model import ARMS, Evidence
from experiments.E4_68J_evidence.relation import references
from experiments.E4_68J_evidence.evaluate import G4, check, digest, seal
from experiments.E4_68H_relations.ledger import purchases, public_geometry
from experiments.E4_68H5_update.observe import BANK, TILES


def project(motion, index, weight):
    """Pull the last grid's segment-specific support to its hypothesized antecedents.

    The missing mass stays missing. Last tap already has the correct coordinate.
    Work on a few histories at a time. Returns H x action x 4 x (time * patch).
    """
    b, a, c, n = motion.shape
    result = []
    padded = torch.nn.functional.pad(motion, (1, 0))
    for t in range(4):
        ids = index[:, t].long().reshape(b, 1, 1, -1) + 1
        linked = padded.gather(-1, ids.expand(-1, a, c, -1)).reshape(b, a, c, n, -1)
        result.append((linked * weight[:, None, None, t]).sum(-1))
    return torch.cat([*result, motion], dim=-1)


def records(net, hidden, common, edges, motion):
    """Preserve the action-conditioned local content, including unobserved-depth tokens."""
    output = net(hidden, (*common, *edges))
    site = output[1].flatten(-2)
    value = output[6]
    mass = edges[1].sum(-1).flatten(1)
    change = project(motion, *edges)
    # A compact audit of how much paired HY content has changed in the learned subspace.
    diff = output[-1][..., net.width:]
    gate = net.gate(common[1]).view(*common[1].shape[:2], 3, net.width).softmax(2)
    b, a = gate.shape[:2]
    pair = torch.bmm(gate.flatten(2), diff.square().flatten(2).transpose(1, 2)) / net.width
    return dict(site=site, vote=value, pair=pair, mass=mass,
                risk=output[0].sigmoid(), lift=change)


@torch.no_grad()
def main(out, prep, cap, mapper, mapped, tiles):
    device = setup()
    info = inputs(prep, cap)
    meta = json.loads((mapped/'done.json').read_bytes())
    pin = json.loads((mapper/'done.json').read_bytes())
    check(digest(mapped/'learned.npz') == G4 and digest(mapper/'done.json') == meta['transport']
          and meta['public'] == info['public'] and meta['capture'] == digest(cap/'done.json')
          and digest(tiles/'done.json') == TILES and digest(tiles/'geometry.npz') == BANK,
          'frozen inputs')
    common, action = common_inputs(prep, device)
    book = purchases(tiles, 'geometry')
    with np.load(prep/'public.npz') as data:
        sphere, motion = references(data, device)
        local, center = public_geometry(data, book['ids'])
    files = {}
    f.write(out, 'public', dict(action=action, g=common[4].cpu().numpy(),
            sphere=sphere.cpu().numpy(), when=common[3].cpu().numpy(),
            distance=common[2].cpu().numpy(), valid=common[0][..., 6].flatten(1).bool().cpu().numpy(),
            motion=motion.cpu().numpy(), ids=book['ids'], center=center, local=local), files)
    f.write(out, 'feedback', book, files)
    bank = f.hidden(cap, info['index'], device)
    audit = []
    for fold in range(4):
        edges = same_fold(mapper, pin, 'hy', fold, device)
        for seed in f.SEEDS:
            name = 'learned_'+str(seed)
            net, test = checkpoint(mapped, meta, name, seed, 'early', fold, device,
                                   lambda _: Evidence(ARMS['replay']))
            check(digest(mapped/(name+'.npz')) == meta['files'][name+'.npz'], 'prediction receipt')
            parts = []
            chunks = [test, *np.array_split(f.fold_ids(fold)[0], 3)]
            order = np.argsort(np.concatenate(chunks))
            check(np.array_equal(np.concatenate(chunks)[order], np.arange(39)), 'partition')
            for indices in chunks:
                sl = torch.as_tensor(indices, device=device)
                fields = records(net, bank[sl], tuple(x[sl] for x in common),
                                 tuple(x[sl] for x in edges), motion[sl])
                parts.append({k: v.cpu().numpy() for k, v in fields.items()
                              if k not in ('lift', 'mass') or seed == f.SEEDS[0]})
            rows = {k: np.concatenate([p[k] for p in parts])[order] for k in parts[0]}
            with np.load(mapped/(name+'.npz')) as z:
                err = float(np.abs(rows['risk'][test]-z['risk'][test]).max())
                drift = float(np.abs(rows['site'][test]-z['site'][test].reshape(len(test), 34, -1)).max())
                alarms = int(np.sum((rows['risk'][test] >= .5) != (z['risk'][test] >= .5)))
                print('replay', fold, seed, err, drift, alarms, flush=True)
            check(alarms == 0 and err < 3e-6 and drift < 1e-5, 'G4 replay')
            if seed == f.SEEDS[0]:
                shared = dict(index=edges[0].cpu().numpy(), weight=edges[1].cpu().numpy(),
                              mass=rows.pop('mass'), lift=rows.pop('lift'))
                f.write(out, f'edges_{fold}', shared, files)
            f.write(out, f'field_{fold}_{seed}', rows, files)
            audit.append(dict(seed=seed, fold=fold, test=test.tolist(), risk=err, site=drift))
            print(audit[-1], flush=True)
    seal(out, public=info['public'], mapped=digest(mapped/'done.json'), transport=meta['transport'],
         capture=meta['capture'], feedback=BANK, audit=audit, files=files,
         allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

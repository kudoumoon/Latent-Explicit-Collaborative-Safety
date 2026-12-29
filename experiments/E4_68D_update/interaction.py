"""Pre-specified alternative. One scalar response modulates site-to-paid differences."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

from . import train as d
from .train import a, b, c, digest, dump, require


class Interaction(d.Reader):
    def __init__(self):
        super().__init__('interaction')

    def aggregate(self, h, refute, drop=False, distance=None):
        logits, part, q = super().aggregate(h, refute, drop=drop)
        if distance is None:
            return logits, part, q
        # [direction, segment, paid site, remaining site, channel].
        difference = (h.unsqueeze(-3)-h.unsqueeze(-2)).tanh()
        shifted = (1+difference)*self.distance(distance[..., None]).unsqueeze(-2)
        relation = F.pad(shifted, (0, 0, 0, 0, 1, 0))*self.legal[..., None]
        pooled = relation.sum(-2)/self.legal.sum(-1)[:, None]
        def add(x, layer):
            return F.linear(x, layer.weight).squeeze(-1)
        return (logits+add(pooled, self.event), part+add(relation, self.source),
                q+add(relation, self.conditional))


def main(out, base, cache, seg, labels, prep, pin, seed):
    require(torch.cuda.device_count() == 1 and seed in a.SEEDS, 'single GPU')
    torch.cuda.set_per_process_memory_fraction(6144*2**20/torch.cuda.mem_get_info()[1])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    raw, geom, ids = b.observations(base, cache)
    x = a.physical(seg, ids)
    y = b.supplemental(labels, ids)
    gap = c.teacher(prep, pin, ids, x['counts'])
    proof = (x['counts'] > 0).reshape(336,3,9)
    geo = geom.cuda()
    split = np.repeat(a.s.chosen.old.FOLD,2)
    margin = torch.tensor(np.arctan(gap/c.RADIUS)*2/np.pi, dtype=torch.double, device='cuda')
    pred, fits = {}, {}
    for k in range(6):
        tr, te = (np.flatnonzero(v) for v in (split != k, split == k))
        data = (x['refuted'].reshape(proof.shape), proof, (y['truth']=='PENETRATION').reshape(336,3))
        group = (tr//14)*2+tr%2
        aux, _ = d.teacher(proof, gap, tr, 'relation',seed)
        torch.manual_seed(seed)
        torch.cuda.reset_peak_memory_stats()
        model = Interaction().double().cuda()
        h = raw[tr].to(device='cuda',dtype=torch.double)
        stats = a.stats(h,geo[tr])
        args = (*a.normalize(h, geo[tr], stats), *(torch.from_numpy(v[tr]).cuda() for v in data),
                torch.from_numpy(aux).cuda(), margin[tr], torch.from_numpy(group).cuda())
        del h
        losses = d.optimize(model, args, seed)
        del args
        key = 'interaction'+str(k)
        f = out/(key+'.pt')
        with f.open('xb') as stream:
            torch.save(dict(model=model.state_dict(),stats=stats,fold=k,arm='interaction',
                            epochs=a.EPOCHS,seed=seed,dim=2048),stream)
        ck = torch.load(f, weights_only=True, map_location='cuda')
        cp = Interaction().double().cuda()
        cp.load_state_dict(ck['model'])
        cp.eval()
        require(all(torch.equal(x,y) for x,y in zip(model.parameters(),cp.parameters())), 'weights')
        test = a.normalize(raw[te].to(device='cuda',dtype=torch.double), geo[te], ck['stats'])
        for name, z in d.replay(cp,*test, margin[te]).items():
            if name not in pred:
                pred[name] = np.full((336,*z.shape[1:]), np.nan)
            pred[name][te] = z.cpu().numpy()
        del test
        fits[key] = dict(losses=losses, weights=digest(f), held=(te[::2]//2).tolist(),
                         parameters=sum(p.numel() for p in cp.parameters()),
                         peak_reserved=torch.cuda.max_memory_reserved(),
                         peak_allocated=torch.cuda.max_memory_allocated())
        print(seed, key, flush=True)
    require(all(np.isfinite(v).all() for v in pred.values()), 'missing')
    files = {'interaction.npz':b.replay.d.seal(out/'interaction.npz', pred)}
    print(dump(out/'done.json', dict(script=digest(__file__), parent=digest(d.__file__),
          reader=digest(b.__file__), cache=a.s.CACHE, seg=a.SEG, labels=b.replay.m.PIN,
          capture=b.prior(base,'a68capture3')[1], teacher=pin, seed=seed, epochs=a.EPOCHS,
          arms=['interaction'],fits=dump(out/'fits.json', fits), files=files)))


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:7]),sys.argv[7],int(sys.argv[8]))

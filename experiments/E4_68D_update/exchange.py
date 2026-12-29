"""Descriptive test only. Exchange selected components in matched pairs of histories."""
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_68A_relation import contrast
from experiments.E4_68B_value import groups
from .train import a, b, digest, dump, require, reload
from . import train


def transfer(x, support, top):
    """Orthogonal projections on the diagonal and anti-diagonal of the two time slots."""
    change = x.flip(0)-x
    common = change.mean(-3, keepdim=True)
    mask = torch.as_tensor(support)[None,:,None,None,None,None]
    peak = torch.arange(9)[None] == top[:,None]
    destinations = {'whole':change, 'group':change*mask, 'rest':change*~mask,
                    'common':common*mask, 'difference':(change-common)*mask,
                    'peak':change*peak[:,:,None,None,None,None]}
    return {key:x+v for key,v in destinations.items()}


@torch.no_grad()
def main(out, root, cache, seg, labels, prep, *pairs):
    torch.set_num_threads(2)
    raw, geo, ids = b.observations(root, cache)
    bank = a.physical(seg, ids)
    y = b.supplemental(labels,ids)
    _, choices = contrast.validate(ids,bank['counts'],y['truth'])
    report, rows, pins = {}, [], {}
    require(len(pairs) == 6, 'three jobs')
    for path, pin in zip(pairs[::2],pairs[1::2]):
        path = Path(path)
        meta = b.replay.m.check(path,pin)
        require(meta['script'] == digest(train.__file__) and meta['seg'] == a.SEG and
                meta['cache'] == a.s.CACHE and digest(path/'fits.json') == meta['fits'], 'fit')
        import json
        fits = json.loads((path/'fits.json').read_bytes())
        for arm in ('mean','relation','unpaired'):
            name = arm+str(meta['seed'])
            require(name not in report and arm in meta['arms'], 'arm')
            models = []
            pins[name] = pin
            for k in range(6):
                key = arm+str(k)
                f = path/(key+'.pt')
                require(digest(f) == fits[key]['weights'] and
                        fits[key]['held'] == np.flatnonzero(a.s.chosen.old.FOLD == k).tolist(), 'held')
                m, ck = reload(f)
                require((ck['arm'],ck['seed'],ck['fold']) == (arm,meta['seed'],k), 'model')
                models.append((m, ck['stats']))
            keys = {}
            require(digest(path/(arm+'.npz')) == meta['files'][arm+'.npz'], 'sealed prior')
            with np.load(path/(arm+'.npz')) as f:
                z = np.logaddexp.accumulate(f['neutral_event'][:,:,0],axis=1)
            for pair, (pos, neg) in enumerate(choices['event']):
                i,s,j = pos
                u = neg[0]
                require(pos[1:] == neg[1:] and i//7 == u//7, 'same action')
                model, stats = models[a.s.chosen.old.FOLD[i]]
                ix = [2*i+s,2*u+s]
                x, g = a.normalize(raw[ix].double(),geo[ix,:j+1],stats)
                prior, site = groups.prior(model,x,g)
                np.testing.assert_allclose(prior,z[ix,:j+1],atol=1e-8,rtol=1e-8)
                mask = bank['counts'][pos] > 0
                where = torch.as_tensor(site[:,-1].argmax(-1))
                changed = transfer(x,mask,where)
                mix = torch.cat(list(changed.values()))
                post, _ = groups.prior(model,mix,g.repeat(len(changed),1,1,1))
                for kind, p in zip(changed,post.reshape(len(changed),2,-1)):
                    crossed = int((p[0,-1]<0) and (p[1,-1]>=0))
                    event = 'move' if i%7 else 'remove'
                    category = event+str(j)
                    r = keys.setdefault(kind+'_'+category,[0,0,0,0])
                    r[0]+=1
                    r[1]+=crossed
                    r[2]+=int((p[0,-1]<prior[0,-1]) and (p[1,-1]>prior[1,-1]))
                    r[3]+=int(crossed and prior[0,-1]>=0 and prior[1,-1]<0)
                    rows.append(dict(model=name,pair=pair,history=i,other=u,side=s,prefix=j,
                        event=event,normal=y['truth'][neg],mode=kind,sites=' '.join(map(str,ids[i,s,mask])),
                        before=prior[0,-1],control=prior[1,-1],after=p[0,-1],reverse=p[1,-1],
                        short_after=p[0,0],short_reverse=p[1,0]))
            report[name]=keys
            print(name,flush=True)
    files = {'exchanges.csv':contrast.write(out/'exchanges.csv',rows)}
    output = dict(models=report,fields=['n','both_threshold','both_direction','both_correct_then_cross'])
    print(dump(out/'done.json', dict(script=digest(__file__),models=pins,files=files,
                                     summary=dump(out/'summary.json',output))))


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:7]),*sys.argv[7:])

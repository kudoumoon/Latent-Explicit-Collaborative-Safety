"""C26-S2. One requested Movement. C25 q remains independent of the segment alarm."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_67C25_response import demo
from wms.safemove import require
from . import evaluate as e

s, c, d = e.s, e.c, e.d


def trigger(p, q):
    return dict(risk=p >= .5, evidence=q >= .5, union=(p >= .5) | (q >= .5),
                always=np.ones_like(q, bool))


class Service:
    def __init__(self, folder, pin, cache, earlier):
        track = c.old.check(folder, pin)
        require(track['cache'] == s.CACHE and track['weights'] == s.PIN and
                digest(folder/'fits.json') == track['fits'], 'training provenance')
        self.reader = demo.Replay(earlier, s.PIN, cache)
        trace = json.loads((folder/'fits.json').read_bytes())
        self.heads = []
        for k in range(6):
            key = 'prefix'+str(k)
            path = folder/(key+'.pt')
            require(digest(path) == trace[key]['weights'], 'checkpoint')
            self.heads.append(s.restore(path))
        bank = c.old._npz(folder/'physical.npz', track['physical'], ('refuted','counts','ids'))
        require(np.array_equal(self.reader.ids, bank['ids']) and
                np.array_equal(bank['counts'], self.reader.count.swapaxes(-1,-2)), 'reply key')
        self._refuted = bank['refuted']

    @torch.no_grad()
    def read(self, i, action, center, rule='union'):
        require(0 <= i < 168 and 0 <= action < 6, 'history, movement')
        side, j = divmod(action, 3)
        scope = slice(side*3, action+1)
        rows = {k:v[i:i+1] if k == 'h' else v[i:i+1,scope] for k,v in self.reader.data.items()}
        fold = c.old.FOLD[i]
        encode, head = self.reader.models[fold], self.heads[fold]
        batch = s.fit.train.batch(rows, np.array([0]), 'cpu')
        require(batch['mask'].all() and batch['mask'].shape == (1,j+1,9), 'prefix')
        r,q,state = encode(**batch)
        bank = torch.cat((state, q[..., None], r[..., None, None].expand_as(q[..., None])), -1)
        flag = torch.zeros_like(q, dtype=torch.bool)
        prior, sites, *_ = head(bank, flag)
        p = float(prior[0,-1,0].sigmoid())
        base = str(self.reader.base[i,side,j])
        ids = self.reader.ids[i,side]
        own = int(sites[0,-1,0].argmax())
        result = dict(history=i, side=side, length=d.LENGTHS[j], movement=rows['moves'][0,-1].tolist(),
                      initial=base, final=base, p=p, proposal=int(ids[own]), reads=[],
                      prefix=prior[0,:,0].sigmoid().tolist(), first_q=float(q[0,-1,own].sigmoid()))
        if base == 'REJECT':
            return result

        def pay(a):
            count = self.reader.count[i,side,a,:j+1]
            refute = self._refuted[i,side,:j+1,a]
            result['reads'].append(dict(tile=int(ids[a]), count=count.tolist(), refuted=refute.tolist()))
            if count[-1]:
                result['final'] = 'REJECT'
                return True
            flag[0,:,a] = torch.from_numpy(refute)
            return False

        if not center:
            if trigger(p, result['first_q'])[rule]:
                pay(own)
            return result
        if pay(4):
            return result
        risk, site, *_ = head(bank, flag)
        post = float(risk[0,-1,5].sigmoid())
        second = int(site[0,-1,5].argmax())
        require(second != 4, 'repeat')
        checked = torch.zeros_like(flag)
        checked[...,4] = True
        signal = float(encode.conditional(q, state, checked)[0,-1,second].sigmoid())
        result.update(post=post, updated=risk[0,:,5].sigmoid().tolist(),
                      next_site=int(ids[second]), updated_q=signal)
        if trigger(post, signal)[rule]:
            pay(second)
        return result


def tie_stats(priority, positive, number):
    require(0 < number <= len(priority), 'cap')
    cut = np.sort(priority)[-number]
    ahead = priority > cut
    tied = priority == cut
    sure = int(positive[ahead].sum())
    k = number-int(ahead.sum())
    n, good = int(tied.sum()), int(positive[tied].sum())
    return dict(n=n, k=k, tied_good=good, expected=sure+k*good/n,
                low=sure+max(0,k-n+good), high=sure+min(good,k))


def pick(x, a):
    return np.take_along_axis(x,a[...,None],-1)[...,0]


def verify(out, folder, pin, cache, earlier, ev, seal, labels):
    service = Service(folder, pin, cache, earlier)
    info = c.old.check(ev, seal)
    require(info['trained'] == pin and digest(ev/'scores.npz') == info['scores'], 'scores')
    with np.load(ev/'scores.npz', allow_pickle=False) as z:
        x = dict(z)
    reader = service.reader
    base = reader.base
    allow = base == 'PASS'
    traces, schedules = {}, {}
    for mode in ('self','center'):
        for name in ('prefix_none','early'):
            first = mode == 'self'
            active = allow if first else allow & (reader.count[:,:,4] == 0)
            def get(k, field, mode=first):
                return x[k+'__'+field] if mode else x[k+'__'+field][...,4,:]
            p = x[name+'__risk'] if first else x[name+'__after'][...,4]
            scores = 'chance' if first else 'conditional'
            a = get(name,scores)
            index = (a if first else np.where(np.arange(9)!=4, a, -np.inf)).argmax(-1)
            q = pick(get('early',scores), index)
            for rule, purchased in trigger(p, q).items():
                use = active & purchased
                action = np.where(use, index, -1)
                schedules[f'{mode}_{name}_{rule}'] = action
    plan = d.seal(out/'requests.npz', schedules)
    for key, action in schedules.items():
        hit = np.zeros_like(allow)
        if key.startswith('center'):
            hit = allow & (reader.count[:,:,4] > 0)
        i,a,j = used = np.where(action >= 0)
        hit[used] = reader.count[i,a,action[used],j] > 0
        traces[key] = np.where(hit,'REJECT',base)
    replay = d.seal(out/'actions.npz', traces)
    runs = {}
    for mode in ('self','center'):
        rows = [service.read(i,a,mode == 'center') for i,a in np.ndindex(168,6)]
        name = mode+'_prefix_none_union'
        for i,a,j in np.ndindex(c.SHAPE):
            row = rows[i*6+a*3+j]
            idx = i,a,j
            position = schedules[name][idx]
            n = (position >= 0)*1+int(mode=='center' and allow[idx])
            require(len(row['reads']) == n and row['final'] == traces[name][idx] and
                    abs(row['p']-x['prefix_none__risk'][idx]) < 1.e-9, 'single movement')
            if position >= 0:
                require(row['reads'][-1]['tile'] == reader.ids[i,a,position], 'purchase')
            if 'post' in row:
                require(abs(row['post']-x['prefix_none__after'][idx][4]) < 1.e-9, 'update')
        runs[mode] = rows
    evidence = dump(out/'replay.json',runs)
    previous = c.old.check(labels, e.PRIOR)
    truth, = s.fit.cf.b.select(labels/'private.npz', previous['private'], ('truth',))
    result = dict(tables={}, debut={}, ties={}, examples={})
    for name, value in traces.items():
        count = int((schedules[name] >= 0).sum())
        queries = count+int(allow.sum())*name.startswith('center')
        result['tables'][name] = dict(d.counts(truth,base,value), calls=count, total=queries)
    danger = truth == 'PENETRATION'
    new = danger & ~np.pad(danger[...,:-1], ((0,0),(0,0),(1,0)))
    for name in ('C24_H','early','whole_none','prefix_none'):
        pos = x[name+'__chance'].argmax(-1)
        proof = pick(reader.count.swapaxes(-1,-2),pos) > 0
        result['debut'][name] = dict(n=new.sum((0,1)).tolist(), found=(new & proof).sum((0,1)).tolist(),
                                    alerted=(new & (x[name+'__risk']>=.5)).sum((0,1)).tolist())
    active = allow & (reader.count[:,:,4] == 0)
    for name, value in [('length',np.broadcast_to(np.arange(3),base.shape)),
                        ('prefix',x['prefix_none__after'][...,4]),('prior',x['early__after'][...,4])]:
        result['ties'][name] = tie_stats(value[active],danger[active],204)
    for mode, rows in runs.items():
        result['examples'][mode] = [dict(rows[i*6+3*a+j],truth=str(truth[i,a,j]))
                                    for i in (28,34,49,55) for a,j in np.ndindex(2,3)]
    dump(out/'done.json', dict(script=digest(__file__), trained=pin, evaluation=seal, truth=e.PRIOR,
         plan=plan, actions=replay, replay=evidence, summary=dump(out/'summary.json',result)))


if __name__ == '__main__':
    torch.set_num_threads(1)
    command, *args = sys.argv[1:]
    if command == 'verify':
        verify(Path(args[0]),Path(args[1]),args[2],*map(Path,args[3:6]),args[6],Path(args[7]))
    else:
        require(command == 'one' and args[6] in ('self','center'), 'command')
        panel = Service(Path(args[0]),args[1],Path(args[2]),Path(args[3]))
        print(json.dumps(panel.read(int(args[4]),int(args[5]),args[6]=='center'),
                         indent=2,allow_nan=False))

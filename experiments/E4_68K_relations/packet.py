"""E4.68-K offline integration. One query, separate readers. No label or execution input."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit

from .dispute import AUDIT, SEEDS, loaded, e
from .final import withdrawn
from .ledger import Ledger
from .memory import plan, POLICIES

DISPUTE = 'df1e46e61bc0b33eff35db639aca556c7eb10bed35783427e8074b4a7d756720'


def supplemental(reference, partner, floor, conditional):
    original = reference >= .5 or floor
    eligible = not original and partner >= .5
    add = eligible and conditional >= .5
    return dict(i8=float(reference), k2=float(partner), protected=bool(floor),
                original=bool(original), eligible=bool(eligible),
                conditional=float(conditional) if eligible else None,
                supplemental=bool(add), warning=bool(original or add))


class Packet:
    """All 39 histories need the original development cache, never the simulator labels."""

    def __init__(self, prep, h5, field, fit, dispute):
        prep, h5, field, fit, dispute = map(Path, (prep, h5, field, fit, dispute))
        e.check(e.digest(dispute/'done.json') == DISPUTE and
                e.digest(prep/'public.npz') == e.PUBLIC, 'packet inputs')
        pin = json.loads((dispute/'done.json').read_bytes())['files']['fits.json']
        e.check(e.digest(dispute/'fits.json') == pin, 'conditional fit')
        self.beta = {k: np.asarray(v['coef']['scores']['beta']) for k,v in
                     json.loads((dispute/'fits.json').read_bytes()).items()}
        self.ledger = Ledger(field, fit, h5)
        self.delta, self.base, _ = e.frozen(h5)
        _, self.guard = e.geometry(prep/'public.npz')
        sites = np.empty((39, 34, 5, 30, 52), np.float32)
        for fold in range(4):
            self.ledger._cache(fold)
            values = np.mean([z['site'] for z in self.ledger.fields], axis=0, dtype=float)
            sites[list(self.ledger.rows)] = values.reshape(-1, 34, 5, 30, 52)
        with np.load(prep/'public.npz') as data:
            self.memory = plan(sites, data)
        for mode in POLICIES:
            for stage in ('write', 'keep'):
                key = mode+'_'+stage
                self.memory[key+'_withdrawn'] = withdrawn(
                    self.memory[key], self.ledger.book['ids'], self.ledger.book['drop'])

    def query(self, h, d):
        row = self.ledger.query(h, d)
        probs, marginal = [], []
        for seed in SEEDS:
            r = row['seeds'][str(seed)]
            # Reconstruct from the joint law. Cached K2 scores only enter the ledger's drift check.
            partner = 1.-r['paid_table'][0]
            terms = [1., logit(r['g4'])+self.delta['paid'][h, d], logit(partner)]
            impact = self.beta[f'{h//3%4}_{seed}'] * terms
            e.check(np.isfinite(impact).all(), 'supplement log odds')
            r['dispute_terms'] = impact.tolist()
            probs.append(expit(impact.sum()))
            marginal.append(partner)
        floor = self.guard[h, d] and self.base['g4'][h, d] >= .5
        row['forecast'] = supplemental(self.base['measured'][h,d], np.mean(marginal),
                                       floor, np.mean(probs))
        row['k2_recorded'] = row.pop('risk')
        row['storage'] = {k: v[h,d].tolist() for k,v in self.memory.items()}
        e.check(row['storage']['direct'] == [n['address'] for n in row['nominations']],
                'address changed')
        return row


def main(out, prep, h5, field, fit, dispute, audit):
    packet = Packet(prep, h5, field, fit, dispute)
    path = out/'packets.jsonl.gz'
    shape = (39, 34)
    emitted = {k: np.zeros(shape, bool) for k in ('original','eligible','supplemental','warning')}
    rows = set()
    with path.open('xb') as stream, gzip.GzipFile(fileobj=stream, mode='wb', mtime=0) as fp:
        for fold in range(4):
            for h in np.flatnonzero(np.arange(39)//3 % 4 == fold):
                for d in range(34):
                    row = packet.query(int(h), d)
                    rows.add((h,d))
                    for key in emitted:
                        emitted[key][h,d] = row['forecast'][key]
                    fp.write((json.dumps(row, allow_nan=False)+'\n').encode())
    e.check(len(rows) == 1326, 'missing packet')
    # Compare complete outputs only after closing the replay. No truth table needed.
    m = json.loads((dispute/'done.json').read_bytes())
    k = loaded(dispute/'snapshot.npz', m, 'snapshot')
    e.check(e.digest(audit/'done.json') == AUDIT, 'location receipt')
    old = loaded(audit/'locations.npz', json.loads((audit/'done.json').read_bytes()), 'locations')
    keys = [name for name in packet.memory if not name.endswith('_withdrawn')]
    for key in keys:
        e.check(np.array_equal(old['G4_'+key], packet.memory[key]), key)
    g = k['I8_alarm'][-1]
    p = k['scores_positive_alarm'][-1]
    for key, match in dict(original=g, eligible=k['scope'][-1] & ~g,
                           supplemental=p & ~g, warning=p).items():
        e.check(np.array_equal(match, emitted[key]), key)
    e.check(not (g & ~p).any(), 'original withdrawn')
    e.seal(out, packets=e.digest(path), dispute=DISPUTE, audit=AUDIT, queries=len(rows),
           unchanged=keys, counts={key:int(flag.sum()) for key,flag in emitted.items()})


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

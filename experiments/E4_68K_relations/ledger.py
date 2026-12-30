"""Read-only K4 queries on K1, K2 frozen and the H5 measurement summary.

No scorer input. Four nominations refer to the G4 ensemble. Each seed's
local terms explain only the final block of its activity logit. Neither a
withdrawal of an old static point nor a missing match grants clearance.
"""
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax

from experiments.E4_68F_relations.score import check, digest, top_four, TAPS, SIZE
from experiments.E4_68G_relations.transport import REF
from .joint import law
from .readout import fixed_basis, receipts, basis

FIELD = '052ed07cafdd5c79f1a883fa5a91f68441a16622e725793f5e48d49972cbe200'
FIT = '9cb5379dc59b06ea0caf0698fb8dbd9ead2ca9f6da6255259f675f8dff59ebc4'
SEEDS = (6801, 6802, 6803)
CHANNELS = ('first_increase', 'first_decrease', 'second_increase', 'second_decrease')
CONTENT = ('tanh_vote', 'log1p_pair', 'link_mass', 'valid_center')
TERMS = ('fixed_context', 'center', 'measured', 'overlap', 'ticket_state', 'linked_content')
BITS = ('hit', 'refute', 'unknown', 'fresh_old', 'moving', 'surviving', 'center_flow')


def _load(path, pin, keys, rows=None):
    check(digest(path) == pin, path.name)
    with np.load(path, allow_pickle=False) as z:
        values = {k: z[k] if rows is None else z[k][rows] for k in keys}
    for k, value in values.items():
        check(np.isfinite(value).all(), path.name+' '+k)
        value.flags.writeable = False
    return values


def decompose(site, vote, pair, mass, valid, lift, beta, ids):
    """Independent float64 reconstruction of frozen pool, retaining the null mass."""
    q = softmax(site.astype(float))
    weight = lift * q[None]
    denom = weight.sum(-1, keepdims=True)
    scale = np.divide(lift.max(-1, keepdims=True), denom, out=np.zeros_like(denom),
                      where=denom > 0.)
    weight *= scale
    content = np.stack((np.tanh(vote.astype(float)), np.log1p(pair.astype(float)), mass, valid))
    beta = beta.reshape(4, 4)
    total = (weight @ content.T) * beta
    picked = weight[:, ids].T[:, :, None] * content[:, ids].T[:, None, :] * beta
    check(np.isfinite(total).all() and np.isfinite(picked).all(), 'nonfinite local attribution')
    return dict(local_total=total.tolist(), nominated_terms=picked.tolist(),
                beta_local=beta.tolist(), nominated_content=content[:, ids].T.tolist(),
                nominated_weight=weight[:, ids].T.tolist(), g4_mass=q[ids].tolist())


def tickets(public, book, after, h, d):
    """Two halves per patch. Centre times are 36, 42, 48. Drop has only 36, 42."""
    before = public['center'][h, d]
    drop = book['drop'][h, d]
    keep = after[h, d]
    check(not (drop & ~before[..., :2]).any()
          and np.array_equal(keep[..., :2], before[..., :2] & ~drop)
          and np.array_equal(keep[..., 2], before[..., 2]), 'withdrawal scope')
    return [dict(patch=int(p), before=before[i].tolist(), drop=drop[i].tolist(),
                 after=keep[i].tolist(), **{key: book[key][h, d, i].tolist() for key in BITS})
            for i, p in enumerate(public['ids'][h])]


def nomination(address, score, public, edge, h, d, row):
    tap, patch = divmod(int(address), SIZE)
    indices = edge['index'][row, tap, patch]
    weights = edge['weight'][row, tap, patch]
    mass = float(edge['mass'][row, address])
    check((weights >= 0).all() and (indices >= -1).all() and (indices < SIZE).all()
          and np.array_equal(indices == -1, weights == 0)
          and abs(weights.sum(dtype=float)-mass) < 1.e-6 and mass <= 1.000001, 'soft links')
    links = [dict(frame=TAPS[REF[tap]], patch=int(i), weight=float(w),
                  valid=bool(public['valid'][h, REF[tap]*SIZE+i]))
             for i, w in zip(indices, weights) if i != -1]
    valid = bool(public['valid'][h, address])
    # At tap 48 lift uses this ray directly, even though HY content pairs back to tap 36.
    return dict(address=int(address), frame=TAPS[tap], patch=patch, valid=valid,
                score=float(score), links=links, mass=mass,
                arrival=float(public['when'][h, d, address]) if valid else None,
                distance_bias=float(public['distance'][h, d, address]),
                support=edge['lift'][row, d, :, address].tolist())


class Ledger:
    """Cache only one fold of out-of-fold records. Iterate in order (h//3 % 4, h, d)."""

    def __init__(self, field, fit, h5):
        field, fit, h5 = map(Path, (field, fit, h5))
        k1, k2, h = [json.loads((p/'done.json').read_bytes()) for p in (field, fit, h5)]
        check(digest(fit/'done.json') == FIT and digest(field/'done.json') == k2['fields'] == FIELD
              and digest(h5/'done.json') == k2['h5'] and tuple(k2['seeds']) == SEEDS
              and k1['public'] == k2['public'], 'ledger editions')
        self.folder, self.hashes = field, k1['files']
        self.public = self._read('public', ('valid', 'center', 'action', 'g', 'distance',
                                           'when', 'sphere', 'ids'))
        self.book = self._read('feedback', ('ids', 'old', 'now', 'drop', *BITS))
        self.pred = _load(fit/'pred.npz', k2['files']['pred.npz'],
                          ('frozen', 'frozen_pre', 'fixed', 'retained'))
        path = fit/'fits.json'
        check(digest(path) == k2['files'][path.name], 'K2 fits')
        self.fits = json.loads(path.read_bytes())
        motion = _load(h5/'features.npz', h['features'], ('center', 'measured'))
        fixed = fixed_basis(self.public)
        self.state = {}
        for stage, paid in (('pre', False), ('paid', True)):
            state, retained = receipts(self.public, self.book, paid)
            measured = motion['measured'] if paid else np.zeros_like(motion['measured'])
            self.state[stage] = basis(fixed, motion['center'], measured, state,
                                      np.empty((*state.shape[:2], 0)))
        check((self.pred['retained'] == retained[None]).all(), 'paid receipt replay')
        self.after = retained
        self.fold = None

    def _read(self, name, keys, rows=None):
        name += '.npz'
        return _load(self.folder/name, self.hashes[name], keys, rows)

    def _cache(self, fold):
        if self.fold == fold:
            return
        ids = np.arange(39)
        test = ids[ids//3 % 4 == fold]
        for seed in SEEDS:
            meta = self.fits[f'{fold}_{seed}']
            check(meta['test'] == test.tolist() and meta['train'] == ids[ids//3 % 4 != fold].tolist(),
                  'wrong parent fold')
        edges = self._read(f'edges_{fold}', ('index', 'weight', 'mass', 'lift'), test)
        fields = [self._read(f'field_{fold}_{seed}', ('risk', 'site', 'vote', 'pair'), test)
                  for seed in SEEDS]
        self.rows = {h: j for j, h in enumerate(test)}
        self.edge, self.fields, self.fold = edges, fields, fold

    def _seed(self, h, d, row, i, ids):
        field = self.fields[i]
        fit = self.fits[f'{self.fold}_{SEEDS[i]}']['fits']['frozen']
        beta = np.asarray(fit['active'])
        f = float(self.pred['fixed'][i, h, d])
        report = decompose(field['site'][row, d], field['vote'][row, d], field['pair'][row, d],
                           self.edge['mass'][row], self.public['valid'][h], self.edge['lift'][row, d],
                           beta[-16:], ids)
        report.update(fixed=f, g4=float(field['risk'][row, d]))
        for stage, (design, context) in self.state.items():
            x = design[h, d]*beta[:-16]
            terms = [float(t.sum()) for t in np.split(x, [6, 14, 22, 26])]
            terms.append(float(np.sum(report['local_total'])))
            a = expit(sum(terms))
            eta = context[h, d] @ fit['association']
            table = law(f, a, eta)
            frozen = float(self.pred['frozen_pre' if stage == 'pre' else 'frozen'][i, h, d])
            error = abs(float(1.-table[0])-frozen)
            check(error < 1.e-5, 'frozen replay drift')
            report.update({stage: frozen, stage+'_error': error, stage+'_active': float(a),
                           stage+'_eta': float(eta), stage+'_table': table.tolist(),
                           'terms' if stage == 'paid' else 'pre_terms': terms})
        return report

    def query(self, h, d):
        """Return an independent JSON-compatible value. No execution or safety label."""
        check(isinstance(h, (int, np.integer)) and isinstance(d, (int, np.integer))
              and 0 <= h < 39 and 0 <= d < 34, 'history or dispatch')
        h, d = int(h), int(d)
        self._cache(h//3 % 4)
        row = self.rows[h]
        avg = np.mean([field['site'][row, d] for field in self.fields],
                      axis=0, dtype=float).astype(np.float32)
        ids = top_four(avg[None, None])[0, 0]
        items = [nomination(j, avg[j], self.public, self.edge, h, d, row) for j in ids]
        parts = {str(seed): self._seed(h, d, row, i, ids) for i, seed in enumerate(SEEDS)}
        return dict(history=h, dispatch=d, action=self.public['action'][h, d].tolist(),
                    risk=float(self.pred['frozen'][:, h, d].mean()), seeds=parts,
                    nominations=items, tickets=tickets(self.public, self.book, self.after, h, d),
                    channels=CHANNELS, content=CONTENT, term_names=TERMS,
                    ticket_frames=(36, 42, 48), halves=((0., .5), (.5, 1.)))

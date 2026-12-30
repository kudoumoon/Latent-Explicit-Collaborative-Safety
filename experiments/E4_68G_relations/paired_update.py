"""Scoring only. Each supplied likelihood table belongs to one already purchased address."""
import numpy as np


CELLS = ('same_address_same_code', 'same_address_diff_code',
         'diff_address_same_code', 'diff_address_diff_code')


def _signs(values):
    x = np.asarray(values)
    return dict(n=len(x), win=int((x > 0).sum()), tie=int((x == 0).sum()),
                loss=int((x < 0).sum()), mean=float(x.mean()) if len(x) else None)


def _pairs(rows):
    measures = ('prior_margin', 'posterior_margin', 'real', 'swapped', 'net')
    return dict(n=len(rows), **{k: _signs([r[k] for r in rows if r[k] is not None])
                                for k in measures})


def _summary(rows, y, prior, posterior):
    # Two discordant pairs share a history. Count all three members exactly once.
    triples = y.reshape(-1, 3, y.shape[1])
    mixed = np.repeat(triples.any(1) & ~triples.all(1), 3, axis=0)
    stats = _pairs(rows)
    result = dict(pairs=len(rows), triples=int(mixed.sum()//3), real=stats['real'],
                  swapped=stats['swapped'], net=stats['net'],
                  cells={k: _pairs([r for r in rows if r['cell'] == k]) for k in CELLS})
    for name, scores in (('prior', prior), ('posterior', posterior)):
        err = (scores[mixed]-y[mixed])**2
        result[name] = dict(**stats[name+'_margin'], brier_n=len(err),
                            brier=float(err.mean()) if len(err) else None)
    result['brier_change'] = (result['posterior']['brier']-result['prior']['brier']
                              if result['triples'] else None)
    return result


def evaluate(y, selection, response, likelihood, prior, posterior):
    """Return aggregate and per-parent summaries, plus private BLOCK-to-legal pair rows.

    Inputs have shape [3*parents, actions]. Conditional distributions add [legal/BLOCK, code].
    Address changes never authorize a counterfactual lookup.
    """
    if (y.ndim != 2 or y.dtype != bool or not y.size or len(y) % 3
            or any(v.shape != y.shape for v in (selection, response, prior, posterior))
            or likelihood.shape != (*y.shape, 2, 4)):
        raise ValueError('expected complete three-history groups and one selected table per action')
    if (selection.dtype.kind not in 'iu' or (selection < 0).any()
            or response.dtype.kind not in 'iu' or not ((response >= 0) & (response < 4)).all()):
        raise ValueError('invalid purchased address or reply code')
    if (not ((likelihood > 0) & (likelihood <= 1)).all()
            or not np.allclose(likelihood.sum(-1), 1., rtol=0., atol=1.e-6)
            or not all(((p >= 0) & (p <= 1)).all() for p in (prior, posterior))):
        raise ValueError('invalid risk or nonpositive conditional probability')
    logs = np.log(likelihood.astype(float))
    llr = logs[..., 1, :] - logs[..., 0, :]
    prior, posterior = prior.astype(float), posterior.astype(float)
    rows, parents = [], []
    for start in range(0, len(y), 3):
        group = slice(start, start+3)
        local = []
        for i, j, d in np.argwhere(y[group, None, :] & ~y[None, group, :]).tolist():
            h, k = start+i, start+j
            left, right = int(selection[h, d]), int(selection[k, d])
            a, b = int(response[h, d]), int(response[k, d])
            real = float(llr[h, d, a]-llr[k, d, b])
            swapped = net = None
            if left == right:
                swapped = float(llr[h, d, b]-llr[k, d, a])
                net = (real-swapped)/2
            local.append(dict(parent=start//3, d=d, block_h=h, legal_h=k,
                              block_patch=left, legal_patch=right, block_code=a, legal_code=b,
                              cell=CELLS[2*(left != right)+(a != b)], real=real, swapped=swapped,
                              net=net, prior_margin=float(prior[h, d]-prior[k, d]),
                              posterior_margin=float(posterior[h, d]-posterior[k, d])))
        parents.append(_summary(local, y[group], prior[group], posterior[group]))
        rows.extend(local)
    return dict(all=_summary(rows, y, prior, posterior), parents=parents), rows

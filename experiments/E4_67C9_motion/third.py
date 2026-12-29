"""Evaluate the two non-diagonal columns at the remaining history."""
import json
from pathlib import Path
import sys
import numpy as np

from wms.safemove import require
from wms.smb import Development
from .decompose import _summarize
from .metrics import _rectangles
from .physical import verify_input
from .prepare import sha, save
from .score import dispatch, read_scores


def difference(s, rect):
    g, _, h, k, a, b = rect
    r = 3-h-k
    require(np.all((r != h) & (r != k) & (r >= 0) & (r < 3)), 'third history')
    cols = np.stack([a, b])
    return s[g, r, h, cols]-s[g, r, k, cols]


def main(data, prep, fit_c, fit_r, latent, image, out):
    info = verify_input(prep)
    ix, y, gate, scenes = dispatch(Development(data, split='dev'), prep)
    _, rect, _ = next(_rectangles(y, gate))
    g, _, h, k, _, _ = rect
    require(len(g) == 415, 'main panel')
    ids = {}
    units = np.array([ids.setdefault(v, len(ids)) for v in scenes])
    require(sha(fit_c/'support.npz') == json.loads((fit_c/'done.json').read_bytes())['support'],
            'counts')
    with np.load(fit_c/'support.npz', allow_pickle=False) as z:
        n = z['counts'][ix[:, :, 0]//34]
    present = n[g, 3-h-k] > 0
    subset = tuple(t[present] for t in rect)
    report = {}
    for folder, stage, p in [(latent, 'C', fit_c), (image, 'R', fit_r)]:
        orig = read_scores(p, info, stage)
        proof = json.loads((folder/'done.json').read_bytes())
        require(sha(p/'done.json') in proof['inputs'] and (folder/'exit').read_text().strip() == '0'
                and sha(folder/'crossed.npz') == proof['crossed'], 'frozen input')
        with np.load(folder/'crossed.npz', allow_pickle=False) as tables:
            for key in tables.files:
                s = tables[key]
                name = key if stage == 'C' else 'C_'+key+'_local'
                diagonal = s[:, np.arange(3), np.arange(3)]
                require(np.isfinite(s).all() and np.allclose(diagonal, orig[name].ravel()[ix],
                        rtol=0, atol=1e-10), 'source order')
                u = difference(s, rect)
                require(not np.any(u[:, ~present]), 'unsupported evidence')
                if key in ('last', 'template_local'):
                    require(not np.any(u), 'negative control')
                all_n, full = _summarize(u, rect, units)
                active_n, active = _summarize(u[:, present], subset, units)
                report[key] = dict(full=full, active=active)
    require(len(report) == 9, 'all controls')
    save(out/'third.json', dict(total=all_n, observed=active_n, results=report))
    save(out/'done.json', dict(inputs=[sha(p/'done.json') for p in (prep, fit_c, fit_r, latent, image)],
                               third=sha(out/'third.json')))
    print('verified', len(report), 'controls', all_n, active_n)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

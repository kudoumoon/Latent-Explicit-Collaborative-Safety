"""H2: reacquire locked raw pixels. No candidate label is read here."""
from pathlib import Path
import sys

import numpy as np

from experiments.E4_68F_relations import relook as r
from experiments.E4_68G_relations.surface_fit import PUBLIC, geometry_addresses, read_service
from experiments.E4_68G_relations.surface_reply import (REPLIES, PIXELS, digest, flags, sample,
                                                       write, seal)
from .interval import measure

POLICIES = ('geometry', 'point')


def table(pixel):
    # [action, half, frame, row, col], persistent identity within ticket.
    p, c, u, m = (pixel[k].reshape(34, 2, 3, -1)
                  for k in ('conflict', 'cleared', 'unknown', 'moving'))
    r.check(not (c & ~p).any() and not (u & c).any() and not c[:, :, 2].any(),
            'invalid withdrawal')
    old = p[:, :, :2]
    paid = p[:, :, 2, PIXELS].any(-1)
    return dict(old=old[..., 78], now=p[:, :, 2, 78], hit=paid,
                drop=c[:, :, :2, 78], refute=c.any((-1, -2)), unknown=u.any((-1, -2)),
                surviving=(old & ~c[:, :, :2]).any((-1, -2)),
                fresh_old=(old[..., PIXELS] & ~c[:, :, :2, PIXELS]).any((-1, -2)),
                moving=m[:, :, 2, PIXELS].any(-1), center_flow=m[:, :, 2, 78])


def main(out, root, public, observed, replies):
    r.check(digest(public) == PUBLIC and digest(replies) == REPLIES, 'version')
    services = {k: read_service(observed, k) for k in POLICIES}
    with np.load(public) as data:
        action, kin = data['action'], data['k']
        depth = data['z'][:, r.FRAMES].reshape(39, 3, -1)
        ids = geometry_addresses(data)
        r.check(np.array_equal(ids, services['geometry'][0]), 'public geometry')
    yy, xx = np.indices((12, 12))
    fields, match = {}, []
    for h, (folder, k, end) in enumerate(r.requests(root)):
        centre, buy = r.reader(folder)
        r.check(np.array_equal(centre, depth[h]) and np.array_equal(k, kin[h])
                and np.allclose(end, action[h], atol=1.e-9, rtol=0.), 'inputs')
        basis = r.motion_basis(action[h])
        for name, (idx, observed_flow) in services.items():
            resp, tiles = sample(buy, idx[h], centre, k, basis @ basis.T)
            r.check(np.array_equal(resp, observed_flow[h]), 'G9 receipt')
            for j, patch in enumerate(idx[h]):
                y, x = divmod(patch, 52)
                rays = r.rays(12*x+xx, 12*y+yy, k, basis)
                tile, a = tiles[:, j], end @ basis
                counts = r.review(tile, rays, a)
                receipt = flags(tile, counts)
                p = measure(tile, rays, a)
                t = table(p)
                for fr, frame in enumerate(r.FRAMES):
                    mask = p['conflict'].any(1)[:, fr].reshape(34, 144)
                    r.check(np.array_equal(mask[:, PIXELS].sum(1), counts['extra'+str(frame)]),
                            'full sweep')
                for field in ('refute', 'hit', 'gap'):
                    truth = t['unknown'].any(1) | (tile[2] == 0).any() if field == 'gap' else t[field].any(1)
                    r.check(np.array_equal(truth, receipt[field]), 'G4 receipt')
                match.append((h, patch, receipt))
                for key, val in t.items():
                    fields.setdefault(name+'_'+key, []).append(val)
                for key in ('conflict', 'cleared', 'unknown', 'moving'):
                    fields.setdefault(name+'_pixels_'+key, []).append(np.packbits(p[key].reshape(34, 2, 3, -1), -1))
    with np.load(replies) as data:
        for key in ('hit', 'refute', 'gap', 'missing', 'border'):
            comp = data[key]
            r.check(all(np.array_equal(row[key], comp[h, :, p]) for h, p, row in match),
                    'sealed physical comparison')
    r.check(len(match) == 312, 'ticket count')
    files = {}
    for name, (idx, _) in services.items():
        values = {k[len(name)+1:]: np.stack(v).reshape(39, 4, 34, *v[0].shape[1:]).swapaxes(1, 2)
                  for k, v in fields.items() if k.startswith(name+'_')}
        files[name+'.npz'] = write(out, name+'.npz', ids=idx, **values)
    seal(out, files=files, public=PUBLIC, verified=len(match), cost_per_policy=156*143*3,
         replies=REPLIES, service=digest(observed/'done.json'))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

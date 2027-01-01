"""Private array audit of signed relative query effects on the F3 development split."""
from pathlib import Path
import sys
import json
import numpy as np
from audit_field_alerts import read


def main(folder, sha, site):
    with read(folder, 'direction.npz', sha) as d, read(
            site, 'sites.npz', 'ab7b162755b56ecdeb1a19a40a439448bd43851217f53d9bee6a0f6506913812') as labels:
        out = {}
        r = d['radial']
        h, a, k, _ = d['swaps'].T
        upper, lower = labels['upper_m'], labels['lower_m']
        separated = lower > .001
        direct = upper < -.001
        both = np.stack([direct[h, a] & separated[k, a],
                         separated[h, a] & separated[k, a]], axis=1)
        y = d['active_block']
        free = ~(y | d['fixed_block'] | d['contact'])
        ids = [int(i) for i in np.unique(d['family'])]
        def totals(mask):
            return [int((mask & v).sum()) for v in (y, d['fixed_block'] & ~y, free, d['contact'])]
        report = json.loads((folder/'done.json').read_bytes())
        for arm in report['methods']:
            x = d[arm]
            yes, base = x >= 0., r >= 0.
            row = out[arm] = dict(up=totals(yes & ~base), down=totals(~yes & base),
                                  request=totals(yes & (np.arange(34) == 0)),
                                  changes=[[int(i), int(j), int(y[i,j]), int(free[i,j]), int(d['contact'][i,j]),
                                            float(r[i,j]), float(x[i,j])]
                                           for i,j in zip(*np.where(yes != base))])
            row['groups'] = [[group, *totals(yes & (d['family'] == group)[:, None])] for group in ids]
            if arm in ('roll', 'geometry'):
                continue
            cells = d[arm+'_cells']
            np.testing.assert_allclose(cells[:, 0].sum(-1), cells[:, 1].sum(-1), rtol=0., atol=1.e-9)
            for j, label in enumerate(('center', 'raw', 'direct')):
                src = cells[:, j]
                top = src.argmax(-1)
                hit = (src.max(-1) > 0.) & np.take_along_axis(direct, top[..., None], 2)[..., 0]
                target = report['methods'][arm][label]
                if int(hit.sum()) != target['top'] or int((hit & yes).sum()) != target['joint']:
                    raise ValueError('address')
                p, n = (both*(src[h,a]-src[k,a])[:, None]).sum(-1).T
                np.testing.assert_allclose(target['paired'], np.stack([p,n], axis=1), rtol=0., atol=1.e-9)
                def transitions(delta):
                    after = x[h,a]-delta >= 0.
                    rank = x[h,a]-x[k,a] > 0.
                    changed = x[h,a]-x[k,a] > 2.*delta
                    return [int((yes[h,a] & ~after).sum()), int((~yes[h,a] & after).sum()),
                            int((rank & ~changed).sum()), int((~rank & changed).sum())]
                row[label] = dict(P=transitions(p), N=transitions(n))
                if arm in ('signed', 'radial'):
                    row[label]['examples'] = [[int(i), int(u), int(v), int(b), int(top[u,b]),
                                               int(hit[u,b]), float(x[u,b]), float(x[v,b]),
                                               float(p[i]), float(n[i])]
                                              for i, (u, b, v) in enumerate(zip(h, a, k))]
        print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))

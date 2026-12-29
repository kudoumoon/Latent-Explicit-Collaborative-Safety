"""Pair predictions after GPU seal. Intervention outputs are diagnostics, not deployable inputs."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E4_67C4_safety.run import standard, raw, inputs, predict, read, sha, check
from experiments.E4_67C6_readout.metrics import comparison, evaluate, impact, describe

BASE = ('joint', 'risk', 'geometry', 'command', 'full', 'vae')
ATTR = ('joint', 'risk', 'geometry')


def main(out, feat, geom, fit, job, gpu):
    fi, gi, _, _, dev = inputs(feat, geom, fit)
    check(sha(job/'index.json') == '5da9a781466bbe9a3d94778639a36def2ccdaae4c5cbb2a72f1e0d9ad441f091'
          and (gpu/'exit').read_text().strip() == '0', 'seal')
    ix = json.loads((job/'index.json').read_bytes())
    model = read(job, 'fitted.npz', ix['model'])
    probe = json.loads((gpu/'index.json').read_bytes())['predictions']
    check(set(dev) == set(probe) == set(ix['predictions']), 'alignment')
    native = [v['overlap'] for v in probe.values() if v['overlap'] is not None]
    check(len(native) == 8, 'B overlap')
    history, diag = [], {m: [] for m in ATTR}
    for i in dev:
        p = read(job, i+'.npz', ix['predictions'][i])
        y = read(geom, i+'.eval.npz', gi[i]['evaluation'])
        x = raw(i, feat, geom, fi, gi)
        z = standard(x, model)
        neutral = dict(z, H=np.zeros_like(z['H']))
        logits = {m: p[m] for m in BASE}
        logits['NPW'] = np.array(probe[i]['logits'])
        for m in ATTR:
            w = {k.split('__')[1]: v for k, v in model.items() if k.startswith(m+'__')}
            original, s = predict(w, z, x['d'], x['cmd'])
            np.testing.assert_allclose(original, p[m], atol=1e-11, rtol=1e-11)
            np.testing.assert_allclose(s, p[m+'_source'], atol=1e-11, rtol=1e-11)
            if m == 'geometry':
                t = s
            else:
                logits[m+'_mean'], t = predict(w, neutral, x['d'], x['cmd'])
            for a in np.flatnonzero(y['labels'] == 'BLOCK'):
                sup = y['count'][a] > 0
                if not sup.any():
                    continue
                rec = impact(original[a], s[a], t[a], sup, x['d'][a].sum(1))
                diag[m].append(dict(i=i, a=int(a), group=gi[i]['group'], values=rec))
        history.append(dict(i=i, group=gi[i]['group'], f1=int(y['f1']), labels=y['labels'].tolist(),
                            logits={m: [float(x) if j != 1 else None for j, x in enumerate(a)]
                                    for m, a in logits.items()}))
        print('verified', len(history), flush=True)
    stats = {m: evaluate(history, m) for m in history[0]['logits']}
    table = {m: dict(d, brier=comparison(b, stats['NPW'][1]), rank=comparison(r, stats['NPW'][2]))
             for m, (d, b, r) in stats.items()}
    check(table['joint']['rank']['total'] == 28 and table['NPW']['f1']['wins'] == 0, 'anchor')
    summary = {}
    for m, entries in diag.items():
        rows = [v['values'] for v in entries]
        check(len(rows) == 105, 'support')
        hit = [v for v in rows if v['hit']]
        match = [v for v in rows if 'control' in v]
        summary[m] = dict(all=describe(rows), hit=describe(hit), matched=describe(match),
                          missed_hit=describe([v for v in hit if not v['alarm']]))
    (out/'private.json').write_text(json.dumps(dict(history=history, diagnostic=diag), allow_nan=False))
    (out/'summary.json').write_text(json.dumps(dict(metrics=table, decomposition=summary,
         replay=len(native), max_bank_delta=max(native), probe=sha(gpu/'index.json')), allow_nan=False))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

"""Trusted V11 CPU stage. The prediction process receives no label table."""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0,os.environ['V7'])
from experiments.E4_66_admission.run import prepare, validate, digest, sha
from experiments.E4_67B_local.geometry import check, measure, locate


def main(out, root, old, aligned):
    import v11_fetch
    import read7
    from base import candidates
    pins = {root/'private.json':'3e8cc8769c31af37bff5c07b6bdd5dc2400e9909fc9294b4b0bb053ddec59bdf',
            old/'calls.jsonl':'138b42dc41aa8f96ce264bc9ac49bca1f53edf9553e228fc0a0ffb633e1a9364',
            old/'reader.json':'4b989b9846f96b00f12a63c394337dbe0ad8af092d9eccf3b624639abdba8ca4',
            aligned/'pairs.json':'fdc29916903938a7d3c0986ae9b80d19916eaababbf7de406b9fb49207c430ec'}
    for f,h in pins.items():
        check(sha(f) == h, 'source drift')
    for file, pin in json.loads((old/'reader.json').read_bytes()).items():
        check(sha(Path(os.environ['B'])/file) == pin, 'reader')
    calls = {r['trial']:r for r in map(json.loads,(old/'calls.jsonl').read_text().splitlines())}
    check([r['trial'] for r in prepare()] == list(calls), 'scope')
    private = json.loads((root/'private.json').read_bytes())
    results = []
    for pair in json.loads((aligned/'pairs.json').read_bytes()):
        sides = []
        for i in pair['indices']:
            meta = private[i]
            call = calls[meta['trial']]
            x = validate(v11_fetch.fetch(meta['trial']),depth=True,bank=False)
            for name, key in [('rgb','rgb'),('K_rgb','K'),('depth_m','depth')]:
                check(digest(x[name]) == call[key], key)
            check(digest(x['camera_cv'], x['t_s']) == call['motion'] and
                  digest(*(x[k] for k in sorted(x) if k not in {'rgb','depth_m','valid'})) == call['query'],
                  'command')
            n = pair['frames']
            k, T, times, bank, _, _, _ = read7.standard(meta['id'],int(meta['arm']),n,False,False)
            inv = np.linalg.inv(T[-1])
            check(np.allclose(inv@T,x['camera_cv'],atol=1e-6) and np.allclose(times,x['t_s'])
                  and np.allclose(k,x['K_rgb']) and np.allclose(T[-1,:3,3],0), 'coordinate audit')
            check(np.allclose(bank,candidates(bank[0]),atol=1.e-5), 'source bank')
            dirs = bank[[0,13,27]].astype(np.float64)
            equal = dirs[1:] / np.linalg.norm(dirs[1:],axis=1)[:,None]*np.linalg.norm(dirs[0])
            targets = np.concatenate((dirs[:1], equal))
            moves = np.concatenate((bank[[0,1,13,27]], equal))
            cv = np.column_stack([moves,np.zeros(len(moves))])@inv[:3,:3].T
            check(np.allclose(cv[0], x['command_m'],atol=1.e-6)
                  and np.allclose(cv @ T[-1,:3,:3].T, np.column_stack([moves,np.zeros(6)]),atol=1.e-6),
                  'native direction')
            counts = measure(x,T,targets)
            sides.append((counts,x['rgb'],cv))
        u,v = sides
        check(np.array_equal(u[2],v[2]),'different cameras')
        rec = locate(u[0],v[0],u[1],v[1])
        rec.update(moves=u[2].tolist(), indices=pair['indices'])
        results.append(rec)
        print('aligned',len(results),rec['status'],rec.get('counts'),len(rec.get('controls',[])),flush=True)
    check(len(results)==8, 'panel')
    with (out/'locations.json').open('x') as f:
        json.dump(results,f,allow_nan=False)


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))

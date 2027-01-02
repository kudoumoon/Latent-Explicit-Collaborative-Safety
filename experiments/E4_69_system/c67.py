"""Sealed C67 replay. Per-worker inputs exclude labels, other actions and IDs."""
from pathlib import Path
import hashlib
import io
import json
import subprocess
import sys

import numpy as np
import torch

from .c67_query import query, answer
from .implicit_v2 import t, reader, SEEDS, _matches, validate_request
from .v2_release import load_assets
from .window import checked, require

BASE = Path('docs/goal/E4_69/results')


def bind(path, digest):
    return io.BytesIO(checked(Path(path).read_bytes(), digest))


def fingerprint(data):
    return hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


@torch.no_grad()
def worker(fold, pins):
    torch.set_num_threads(1)
    load_assets(Path('/weights'), Path('/extra'), fold)
    with np.load(bind('/request.npz', pins['request'])) as f:
        r = dict(f)
    validate_request(r)
    z = r['z'][-1].ravel()
    require((z>0).all(), 'missing centres')
    a, b = r['basis'].T
    rotation = np.stack([a, b, np.cross(a, b)])
    y, x = np.divmod(np.arange(1560), 52)
    base = (np.stack([x*12+6, y*12+6, np.ones(1560)], 1) @ np.linalg.inv(r['k']).T)*z[:, None]
    xyz = base @ rotation.T
    movement = r['basis'].T @ r['action']
    question = query(xyz, movement)
    sites = question['sites']
    tick = question['tick']
    # The explicit question is fixed before accessing tokens.
    public = reader.public_input(r)
    public['rgb'] = np.load(bind('/item/rgb.npy', pins['rgb']))[None]
    native = torch.load(bind('/item/history.pt', pins['history']), weights_only=True,
                        map_location='cpu')
    require(native.shape==(1, 5, 1560, 6144) and native.dtype==torch.bfloat16, 'tokens')
    bank, obs = t.model_inputs(public, native, np.arange(1), 'cpu')
    require(np.array_equal(base.astype(np.float32), bank.xyz[0].numpy()), 'rays')
    addr = t.rf.me.align.window('cpu')[0].numpy()
    raw = obs.offset[0].numpy()
    offsets = raw.astype(np.float64) @ rotation.T
    predictions, hashes = {}, {}
    for tag, arm in [('H', 'hy'), ('G', 'geometry'), ('X', 'shifted')]:
        probabilities = []
        for seed in SEEDS:
            name = f'{arm}_{seed}_{fold}.pt'
            path = Path('/weights' if tag=='G' else '/extra')/name
            model = torch.load(path, map_location='cpu', weights_only=True)
            pair = t.density.Density(arm, **model['density']).pair
            p = _matches(obs, arm, pair, list(range(1560)))
            delta = (torch.from_numpy(p)[..., None]*obs.offset[0]).sum(-2).float().numpy()
            nodes = np.concatenate([base.astype(np.float32)[None].astype(float),
                                    base.astype(np.float32)[None].astype(float)-delta[::-1]])
            hashes[f'{fold}_{seed}_{arm}'] = fingerprint(nodes)
            probabilities.append(p)
        m = np.stack(probabilities)
        def evaluate(where, ts):
            return answer(xyz, movement, offsets, m, addr, where, ts)
        predictions[tag] = evaluate(sites, [tick])
        if tag=='H':
            wrong = sorted((j+780)%1560 for j in sites)
            predictions.update(global_at=evaluate(range(1560), [tick]),
                               local_sweep=evaluate(sites, range(4, 25)),
                               global_sweep=evaluate(range(1560), range(4, 25)),
                               wrong=evaluate(wrong, [tick]), end=evaluate(sites, [24]),
                               middle=evaluate(sites, [12]))
    print(json.dumps(dict(question=question, readings=predictions, hashes=hashes),
                     allow_nan=False))


def run(out, bank, original, box):
    require(box[0]=='bwrap' and '--unshare-net' in box and '--clearenv' in box, 'isolation')
    prep, prior = [Path((bank/name/'run').read_text().strip())
                   for name in ('e469prepare2', 'e469trails1')]
    inventory = checked((prep/'inventory.sha256').read_bytes(),
                        'da5f9b79d4654747ba25b9b2866b04be16dcc58317c6614355dada5cc3a8712b')
    req = {line[66:]:line[:64] for line in inventory.decode().splitlines()}
    archive = json.loads((BASE/'c53/jobs.json').read_bytes())
    pins = next(x['files'] for x in archive['runs'] if x['mode']=='v2')
    files = json.load(bind(original/'assets.json', pins['assets.json']))
    cases = json.load(bind(original/'sealed.json', pins['sealed.json']))
    all_rows = []
    for idx in sorted(cases, key=int):
        i = int(idx)
        f = prior/f'item{i//2}'
        path = f'requests/{i:03}.npz'
        attestation = dict(request=req[path], rgb=files[str(f/'rgb.npy')],
                           history=files[str(f/'history.pt')])
        command = box + ['--ro-bind', str(prep/'weights'), '/weights', '--ro-bind',
                         str(prior/'extra'), '/extra', '--ro-bind', str(f), '/item',
                         '--ro-bind', str(prep/path), '/request.npz',
                         '--ro-bind', str(Path('configs/implicit').resolve()), '/work/configs/implicit',
                         '/env/bin/python', '-B', '-m', 'experiments.E4_69_system.c67',
                         str(cases[idx]['fold']), json.dumps(attestation)]
        raw = subprocess.check_output(command)
        (out/f'prediction{i}.json').open('xb').write(raw)
        result = json.loads(raw)
        name = f'pred{i}.npz'
        with np.load(bind(original/name, pins[name])) as frozen:
            for key, digest in result['hashes'].items():
                require(fingerprint(frozen[key])==digest, 'C53 motion drift '+key)
            old = json.loads(frozen['record'].item())['hy']
            result['old'] = dict(sites=old['soft_sites'], score=old['probability'])
        all_rows.append(dict(i=i, **result))
        print('sealed', i, flush=True)
    require(len(all_rows)==16, 'panel')
    with (out/'questions.json').open('x') as f:
        json.dump(all_rows, f, allow_nan=False, separators=(',', ':'))


if __name__ == '__main__':
    if len(sys.argv)==3:
        worker(int(sys.argv[1]), json.loads(sys.argv[2]))
    else:
        run(*map(Path, sys.argv[1:4]), sys.argv[4:])

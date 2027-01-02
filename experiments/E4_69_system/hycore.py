"""E4.69 C3b. Frozen HY on verified overlapping development contexts only."""
from collections import Counter
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from experiments.E4_68M_relations import transfer as t
from . import reader, score
from .core import require
from .prepare import PINS
from .static import pinned

BATCHES = {
    78: ('cap2', '78a4d5816ac4e987a5c43a3609eeafcf35ff9b5b5d0a0a78872339a8bd94758e'),
    117: ('cap9', 'c3aa955370241614c8c1b940a7e5f3d12f8ea1712e9cffbf7422a3d3c9918b26'),
    156: ('cap10', '6c48edac5133c0f7ca30bb957271807a924f07d23a584fd9551c2a8a0ef9a17a'),
}
ARMS = t.rf.ARMS
SEEDS = (6801, 6802, 6803)


def identical(a, b):
    return len(a) == len(b) == 3 and all(
        x.dtype == y.dtype and np.array_equal(x, y) for x, y in zip(a, b))


def setup(jobs, dest):
    def job(name):
        p = Path((jobs/('m68'+name)/'run').read_text().strip())
        require((p/'exit').read_text().strip() == '0', name)
        return p

    data = job('expand1')/'data'
    wb = t.wide_bank
    info = json.loads(pinned(data/'done.json', wb.PREPARED))
    with np.load(io.BytesIO(pinned(data/'public.npz', info['public']))) as f:
        cameras = f['k'].astype(np.float64)
    cameras[:, :2, 2] += .5
    cameras[:, :2] /= np.array([[624.], [360.]])
    records = {}
    for start, (name, pin) in BATCHES.items():
        folder = job(name)
        pinned(folder/'done.json', pin)
        sources = wb.capture.manifest(data/'sensors', info['index'], start, start+wb.BATCH)
        records.update(enumerate(wb._records(folder, start, info['index'], sources, cameras), start))
    gp = job('group1')
    meta = json.loads(pinned(gp/'done.json', PINS['group1']))
    with np.load(io.BytesIO(pinned(gp/'partition.npz', meta['files']['partition.npz']))) as f:
        folds = f['fold']
    den = job('density1')
    hashes = json.loads(pinned(den/'done.json', PINS['density1']))['files']
    dest.mkdir()
    for fold in range(4):
        for seed in SEEDS:
            for arm in ARMS[1:]:
                name = f'{arm}_{seed}_{fold}.pt'
                ck = torch.load(io.BytesIO(pinned(den/name, hashes[name])),
                                weights_only=True, map_location='cpu')
                require((ck['arm'], ck['seed'], ck['fold']) == (arm, seed, fold)
                        and ck['train'] == np.flatnonzero(folds[:39] != fold).tolist()
                        and ck['test'] == np.flatnonzero(folds[:39] == fold).tolist(), name)
                torch.save(dict(density=ck['state'], law={k:ck['laws']['point'][k].clone()
                                                         for k in ('weight','bias')}), dest/name)
    return records, folds, data/'sensors'


@torch.no_grad()
def worker(collect=None):
    torch.manual_seed(0)
    with np.load('/request.npz') as f:
        require(t.eligible(f['pose'][None]).item(), 'rotation')
        p = reader.public_input(dict(f))
    p['rgb'] = np.load('/item/rgb.npy')[None]
    native = torch.load('/item/history.pt', map_location='cpu', weights_only=True)
    rows = np.arange(1)
    bank, obs = t.model_inputs(p, native, rows, 'cpu')
    valid = bank.valid & obs.visibility.any(-1).all(1)
    require(valid.any().item(), 'no common sites')
    features = t.tb.stable(p)
    output = []
    for fold in range(4):
        with np.load('/weights/fixed.npz') as f:
            fixed = float(t.tb.score_fixed(features, f, fold)[0, 0])
        scores = {a:[] for a in ARMS}
        supports = {a:[] for a in ARMS}
        for seed in SEEDS:
            suffix = f'_{seed}_{fold}.pt'
            geo = torch.load('/weights/geometry'+suffix, weights_only=True, map_location='cpu')
            net = t.sf.tb.Transport('geometry').eval()
            net.load_state_dict(geo['identity'])
            source = net(None, bank)[0]
            for arm in ARMS:
                ck = geo if arm == 'geometry' else torch.load(
                    '/extra/'+arm+suffix, weights_only=True, map_location='cpu')
                motion, vote = t.density.Density(arm, **ck['density']).weights(obs, source, bank.xyz, rows)
                if collect is not None:
                    collect(fold,seed,arm,bank,source,motion,vote,valid)
                q = t.rf.support(bank, source, motion, valid)[:, 0]
                peak = t.calibrated(q.amax(-1), ck['law']).item()
                scores[arm].append(fixed+(1.-fixed)*peak)
                supports[arm].append(q[0].double().numpy())
        result = {}
        for arm in ARMS:
            support = np.mean(supports[arm], axis=0)
            result[arm] = dict(prob=float(np.mean(scores[arm])), seeds=scores[arm],
                               site=int(support.argmax()) if support.max()>0 else None)
        output.append(result)
    if collect is not None:
        return output
    print(json.dumps(output, allow_nan=False))


def grade(prep, pred, sealed, assoc):
    base = json.loads(pinned(pred/'sealed.json',
                            'fba198382ba28ea63475cd3cccd1255b263f952ae8ae6164351f260560a54056'))
    keys = json.loads((prep/'manager/keys.json').read_bytes())
    report = {}
    for mode in [0, 1, 2, 3, 'associated']:
        rows, tally = [], Counter()
        for idx, item in enumerate(sealed):
            key = keys[idx]
            require(idx//2 == key['sensor'], 'order')
            row = dict(key)
            if item is None:
                row.update(dict.fromkeys(ARMS))
            else:
                f = assoc[idx//2] if mode == 'associated' else mode
                v = item[f]
                require(np.allclose(v['geometry']['seeds'], base[idx][f]['seeds']['geometry'],
                                    rtol=0, atol=1e-6)
                        and (v['geometry']['prob']>=.5) == (base[idx][f]['geometry']>=.5), 'parity')
                for arm in ARMS:
                    row[arm] = v[arm]['prob']
                    tally[arm+'_nomination'] += int(v[arm]['site'] is not None)
                    if arm != 'geometry':
                        tally[arm+'_alarm_changed'] += int((row[arm]>=.5) != (row['geometry']>=.5))
                        tally[arm+'_site_changed'] += int(v[arm]['site'] != v['geometry']['site'])
            rows.append(row)
        report[str(mode)] = dict(counts=dict(tally), **{a:score.summary(rows,a) for a in ARMS})
    return report


def infer_all(jobs, prep, cache, out, command, *, tracks=False):
    require(command[0]=='bwrap' and '--unshare-net' in command, 'isolation')
    index = json.loads(pinned(cache/'private.json',
                              '7c6257253f3be9f14e158d10e73e6d46cf4f52ba3f12bc87c82c6b171cc4eb6e'))
    records, folds, sensors = setup(jobs, out/'extra')
    pins = json.loads((prep/'sensors/index.json').read_bytes())
    result, assoc, seen = [None]*40, {}, set()
    read = t.wide_bank.capture.read
    for s, (_, _, _, _, matches, _) in enumerate(index[:20]):
        if not matches:
            continue
        require(len(matches)==1 and matches[0] not in seen, 'unique match')
        j = matches[0]
        seen.add(j)
        path, meta = records[j]
        new = read(prep/'sensors'/f'{s:03}.npz', pins[f'{s:03}'])
        old = read(sensors/f'{j:03}.npz', meta['source'])
        require(identical(new, old), 'native model inputs')
        assoc[s] = int(folds[j])
        packed = torch.empty(1,5,1560,6144, dtype=t.wide_bank.DT)
        t.wide_bank._copy(packed[0], path, meta, False)
        item = out/f'item{s}'
        item.mkdir()
        np.save(item/'rgb.npy', new[0][:,6::12,6::12])
        torch.save(packed, item/'history.pt')
        for i in (2*s, 2*s+1):
            request = prep/'requests'/f'{i:03}.npz'
            cmd = command+['--ro-bind', str(prep/'weights'), '/weights',
                           '--ro-bind', str(out/'extra'), '/extra',
                           '--ro-bind', str(item), '/item',
                           '--ro-bind', str(request), '/request.npz',
                           '/env/bin/python','-B','-m', 'experiments.E4_69_system.trails' if tracks
                           else 'experiments.E4_69_system.hycore']
            payload = subprocess.check_output(cmd)
            if tracks:
                with (out/f'trails{i}.npz').open('xb') as f:
                    f.write(payload)
                with np.load(io.BytesIO(payload)) as record:
                    result[i] = json.loads(record['original'].item())
            else:
                result[i] = json.loads(payload)
            print('completed', i, flush=True)
    require(len(assoc)==8 and all(assoc[s^1]==f for s,f in assoc.items()), 'pairs')
    return result, assoc


def main(jobs, prep, cache, pred, out, command):
    result, assoc = infer_all(jobs, prep, cache, out, command)
    with (out/'sealed.json').open('x') as f:
        json.dump(result,f,allow_nan=False)
    report = grade(prep,pred,result,assoc)
    with (out/'hy.json').open('x') as f:
        json.dump(report,f,sort_keys=True,indent=2)


if __name__ == '__main__':
    if len(sys.argv) == 1:
        worker()
    else:
        main(*map(Path,sys.argv[1:6]),sys.argv[6:])

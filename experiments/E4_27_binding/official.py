"""Only replay archived prediction snapshots. No benchmark labels or fitting."""
from hashlib import sha256
from types import SimpleNamespace
import gzip
import json
import os
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from experiments.E4_01_dit.run import DT, BASE, WEIGHTS, require, log, initialize
from nopeworld.head.model import load_head
from nopeworld.head.choose import choose
from world_models.hy_worldplay import candidate_camera
from hyvideo.models.transformers.worldplay_1_5_transformer import TimestepEmbedder, get_activation_layer

ROWS = 'data/task1/rows/hy_worldplay.jsonl.gz'
HEAD = 'weights/heads/hy_worldplay/prediction/head.pt'
SOURCE = 'mech_gpu0_1217_1721/paired5880/p35/6c4dafc729c9'
PIN = 'e525351adb1dd819157f82657c980ad95de363c8e7511b82f7e7a42fafb67ce9'


def replay_poses(poses):
    # Match read_jsonl(HEAVY_FIELDS) BEFORE candidate_camera promotes to FP64.
    # Reading the Python floats straight into FP64 changes the ray field.
    result = np.asarray(poses, dtype=np.float32)
    require(result.shape == (34, 5, 4, 4) and np.isfinite(result).all(), 'candidate poses')
    return result


def inputs():
    sources = {
        'NoPeWorld-main/nopeworld/training/replay.py':
            '5f9bc7e7af48258d6c5406934078e2a6ee090cfd0540502b7b19dffbce74e1d3',
        'mech_gpu0_1217_1721/paired5880/replay_work.py':
            '9873d755c3e5d9435b2522cc5e9ab59a483009380e2cd0f799de2936c191f50c',
    }
    for name, expected in sources.items():
        require(sha256((BASE/name).read_bytes()).hexdigest() == expected, 'reader drift')
    files = [BASE/p for p in (ROWS, 'NoPeWorld-main/nopeworld/head/model.py',
                              'NoPeWorld-main/nopeworld/head/choose.py',
                              'NoPeWorld-main/world_models/hy_worldplay.py', HEAD)]
    cases = {}
    for f in sorted((BASE/SOURCE).glob('*/*/prediction.bf16')):
        cases[f.parent.name] = f
        files.extend((f, f.parent/'A.json', f.parent/'A.npz'))
    h = sha256()
    for path in files:
        h.update(f'{sha256(path.read_bytes()).hexdigest()}  {path.relative_to(BASE)}\n'.encode())
    require(h.hexdigest() == PIN and len(cases) == 38, 'official archive drift')
    rows = {}
    with gzip.open(BASE/ROWS) as stream:
        for line in stream:
            row = json.loads(line)
            if row['id'] in cases:
                require(row['id'] not in rows, 'ambiguous row')
                rows[row['id']] = replay_poses(row['candidate_poses']), row['interval_ends']
    require(rows.keys() == cases.keys(), 'row identity')
    return cases, rows


@torch.no_grad()
def main():
    cases, rows = inputs()
    initialize()
    dev = torch.device('cuda')
    head, payload = load_head(BASE/HEAD, dev)
    module = TimestepEmbedder(2048, get_activation_layer('silu'))
    with safe_open(str(WEIGHTS/'ar_distilled_action_model/model.safetensors'), framework='pt') as f:
        module.load_state_dict({k: f.get_tensor('action_in.'+k) for k in module.state_dict()})
    dit = SimpleNamespace(action_in=module.eval().to(dtype=DT).to(dev))
    for i, (key, f) in enumerate(cases.items()):
        row = json.loads((f.parent/'A.json').read_bytes())
        require(row['id'] == key and row['arm'] == 'A', 'case')
        poses, times = rows[key]
        with np.load(f.parent/'A.npz', allow_pickle=False) as z:
            mask = torch.from_numpy(z['valid']).to(dev)[None].bool()
            t = torch.from_numpy(np.fromfile(f, np.uint16)).view(DT).reshape(4, 30, 52, 2048).to(dev)
            cam = candidate_camera(dit, poses, scale=.4, device=dev, dtype=DT)
            ends = torch.tensor(times, dtype=torch.float32, device=dev)[None]
            y = head(t[None, None], cam[None], ends, mask)
            logits, fit = y['safe_logits'], y['intent_logits'].sigmoid()
            selected = choose(logits, fit, mask, keep_index=0, **payload['selection'])
            values = {'risk': 1-selected['P'], 'intent': fit, 'logits': logits}
            same = {k: np.array_equal(v[0].cpu().numpy(), z['prediction_'+k]) for k, v in values.items()}
            action = int(selected['choice'][0]) == row['modes']['prediction']['choice']
            errors = {}
            for k, v in values.items():
                actual, ref = v[0].cpu().numpy(), z['prediction_'+k]
                require(actual.dtype == ref.dtype and actual.shape == ref.shape, 'output format')
                finite = np.isfinite(ref) & np.isfinite(actual)
                require(finite.any(), 'no finite candidates')
                errors[k] = float(np.abs(actual[finite]-ref[finite]).max())
            log(stage='official', case=i, tensor=sha256(f.read_bytes()).hexdigest(),
                pose_sha256=sha256(poses.tobytes()).hexdigest(), max_abs_finite=errors,
                same=same, action=action)
            require(all(same.values()) and action, 'official head drift')
            del cam


if __name__ == '__main__':
    main()


def audit_cpu():
    """Verify the frozen state export and downstream selection, not a head forward."""
    cases, _ = inputs()
    payload = torch.load(BASE/HEAD, map_location='cpu', weights_only=False)
    for i, (key, f) in enumerate(cases.items()):
        row = json.loads((f.parent/'A.json').read_bytes())
        require(row['id'] == key and row['arm'] == 'A', 'case')
        t = torch.from_numpy(np.fromfile(f, np.uint16)).view(DT).reshape(4, 30, 52, 2048)
        v = t.float().mean((0, 1))
        feature = torch.stack([a.mean(0) for a in v.tensor_split(7, dim=0)]).numpy()
        with np.load(f.parent/'A.npz', allow_pickle=False) as z:
            logits, fit, mask = [torch.from_numpy(z[k])[None] for k in
                                 ('prediction_logits', 'prediction_intent', 'valid')]
            selected = choose(logits, fit, mask, keep_index=0, **payload['selection'])
            risk_error = float(np.max(abs((1-selected['P'][0]).numpy()-z['prediction_risk'])))
            action = int(selected['choice'][0]) == row['modes']['prediction']['choice']
            err = float(np.max(abs(feature-z['prediction_feature'])))
            log(stage='selection', case=i, tensor=sha256(f.read_bytes()).hexdigest(),
                risk_error=risk_error, action=action, feature_error=err)
            require(np.allclose(feature, z['prediction_feature'], atol=1e-3, rtol=1e-5)
                    and risk_error < 1e-6 and action, 'archived selection drift')

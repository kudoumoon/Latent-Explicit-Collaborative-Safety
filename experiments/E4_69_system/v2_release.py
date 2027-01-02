"""LECS 2.0.0-rc1. One sealed residential request at a time."""
from dataclasses import dataclass
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np
import torch

from wms.implicit_v2 import SEEDS
from .core import require
from .implicit_v2 import Prediction, infer
from .v2_sources import project
from .window import checked

CONFIG = 'c8ed062831867009d5e507e32c92baf87c96b843be23adf5c503895524bd37e2'


@dataclass(frozen=True)
class Advice:
    request: str
    fold: int
    prediction: Prediction
    intrinsics: np.ndarray

    def columns(self, request, tick, relative, core):
        require(request == self.request, 'wrong request')
        return project(self.prediction.fields, self.fold, tick, self.intrinsics, relative, core)


def load_assets(weights, extra, fold):
    config = Path(__file__).resolve().parents[2] / 'configs/implicit/V2.json'
    pins = json.loads(checked(config.read_bytes(), CONFIG))['checkpoints']
    for name in ['fixed.npz'] + [f'{a}_{s}_{fold}.pt' for a in ('geometry', 'hy') for s in SEEDS]:
        checked(((extra if name.startswith('hy_') else weights) / name).read_bytes(), pins[name])


def read(request_file, item, weights, extra, fold, *, pins, instance):
    """Caller attests to the three aligned asset hashes before opening the request."""
    require(type(fold) is int and 0 <= fold < 4, 'fold')
    require(set(pins) == {'request.npz', 'history.pt', 'rgb.npy'}, 'aligned history manifest')
    token = request_key(instance, fold, pins)
    load_assets(weights, extra, fold)
    def payload(name):
        f = request_file if name == 'request.npz' else item / name
        return io.BytesIO(checked(f.read_bytes(), pins[name]))
    with np.load(payload('request.npz')) as f:
        request = dict(f)
    hidden = torch.load(payload('history.pt'), weights_only=True, map_location='cpu')
    rgb = np.load(payload('rgb.npy'))
    (name, pred, _), = infer(request, rgb, hidden, weights, extra, fold)
    require(name == 'hy', 'release arm')
    return Advice(token, fold, pred, request['k'])


def request_key(instance, fold, pins):
    """The caller must allocate a fresh instance, including on repeated content."""
    require(type(instance) is str and instance.strip(), 'unique caller instance')
    return sha256(json.dumps([CONFIG, instance, fold, pins], sort_keys=True).encode()).hexdigest()


def _worker(fold, pins):
    from dataclasses import asdict
    import sys
    a = read(Path('/request.npz'), Path('/item'), Path('/weights'), Path('/extra'),
             fold, pins=pins, instance='original')
    try:
        a.columns(request_key('other', fold, pins), 1, np.eye(4), list(range(32)))
    except ValueError as exc:
        require(str(exc) == 'wrong request', 'instance isolation')
    else:
        raise ValueError('reused prior request')
    cols = a.columns(a.request, 1, np.eye(4), list(range(32)))
    require(len(set(cols.core + cols.proposed + cols.fill)) == 64, 'columns')
    buf = io.BytesIO()
    record = dict(**asdict(a.prediction.reading), history=a.prediction.history)
    np.savez_compressed(buf, record=json.dumps(record, allow_nan=False), **a.prediction.fields)
    sys.stdout.buffer.write(buf.getvalue())


if __name__ == '__main__':
    import sys
    _worker(int(sys.argv[1]), json.loads(sys.argv[2]))

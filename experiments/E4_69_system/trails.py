"""C35a. Freeze motion hypotheses and source mass before observing the suffix."""
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np

from .window import checked, require, write


def knots(xyz, offsets):
    require(offsets.shape==(3,*xyz.shape),'trail')
    return np.concatenate((xyz[None],xyz[None]-offsets[::-1]))


def worker():
    from . import hycore
    data = {}

    def collect(fold,seed,arm,bank,source,motion,vote,valid):
        mm = hycore.t.rf.mm
        gap = mm.clearance(bank.xyz,motion,bank.plane,bank.action)[:,0]
        weight = source.sigmoid()*(-gap/mm.RADIUS).sigmoid()*valid
        name = f'{fold}_{seed}_{arm}'
        data[name] = knots(bank.xyz[0].double().numpy(),motion[0].double().numpy())
        data[name+'_mass'] = np.stack((weight[0].double().numpy(),vote[0].mean(0).numpy()))
        require(data[name+'_mass'].shape==(2,1560) and
                np.isfinite(data[name+'_mass']).all() and np.isfinite(data[name]).all(),'votes')

    original = hycore.worker(collect)
    stream = io.BytesIO()
    np.savez_compressed(stream,original=json.dumps(original,allow_nan=False),**data)
    sys.stdout.buffer.write(stream.getvalue())


def extract(out,jobs,bank,command):
    from . import hycore
    prep, cache = [Path((bank/k/'run').read_text().strip())
                   for k in ('e469prepare2','e469cache2')]
    expected = json.loads(checked((bank/'archive_c23/e469hy1/sealed.json').read_bytes(),
        'd5d710a93c3c4f945f114b1ee70b74d166158994583503f7aaf9a0f4e5ba9874'))
    start = time.monotonic()
    results,_ = hycore.infer_all(jobs,prep,cache,out,command,tracks=True)
    hashes = {}
    for i,(r,e) in enumerate(zip(results,expected,strict=True)):
        require((r is None)==(e is None),'overlap')
        if r is None:
            continue
        for a,b in zip(r,e,strict=True):
            for key in hycore.ARMS:
                require(a[key]['site']==b[key]['site'] and
                        np.allclose(a[key]['seeds'],b[key]['seeds'],atol=1.e-6,rtol=0),
                        'C3b parity')
        hashes[i] = hashlib.sha256((out/f'trails{i}.npz').read_bytes()).hexdigest()
    require(len(hashes)==16,'P1 development')
    write(out/'trails.json',dict(files=hashes,seconds=time.monotonic()-start))


if __name__=='__main__':
    if len(sys.argv)==1:
        worker()
    else:
        extract(*map(Path,sys.argv[1:4]),sys.argv[4:])

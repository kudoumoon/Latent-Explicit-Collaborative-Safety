"""P1 core. Isolated V3 pass over one native trajectory. No grading files mounted."""
from collections import Counter
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np

from .core import require
from .static import pinned


def calibrated(x, depth):
    basis = x['basis']
    require(basis.shape == (3,2) and np.allclose(basis.T @ basis, np.eye(2),atol=1e-6,rtol=0),
            'calibrated basis')
    up = np.cross(*basis.T)
    path = np.broadcast_to(np.eye(4),(1,25,4,4)).copy()
    path[0,:,:3,3] = np.arange(25)[:,None]/24*x['action']
    require(depth.shape == (49,360,624) and abs(up @ x['action']) < 1e-6, 'native path')
    return dict(camera_cv=x['pose'], K_rgb=x['k'], depth_m=depth, valid=depth>0,
                t_s=np.arange(49)/24., command_m=x['action'], request_cv=path,
                query_index=np.array(48), request_index=np.arange(25)), up


def one():
    from experiments.E4_67C11_value import v3_adapter
    with np.load('/movement.npz') as raw:
        x = dict(raw)
    require(set(x)=={'pose','action','basis','k','z'}, 'single request')
    data,up = calibrated(x,np.load('/depth.npy'))
    result = {}
    for name in ('current','V3'):
        log, (row,) = v3_adapter.replay(data, up_cv=up, current_only=name=='current',
                                        archived=True, protocol='main')
        if log['unsupported'] is None:
            require(log['updates']==(1 if name=='current' else 49) and log['peak']<=19520,'bytes')
        result[name] = dict(log=log, row=row)
    print(json.dumps(result,allow_nan=False,default=lambda v:v.tolist()))


def check_native(root, prep):
    pinned(root/'index.csv','1ee9ae2a924a29c997b978701dd2e082dda2275a34511c5c163e49dfc905e75d')
    config = json.loads(pinned(Path('configs/spatial_memory/V3.json'),
                              'bb7abdf57b7a899fe14c4cb26709f87dc14dde57c48ff5527844fc96e2cbec3d'))
    for name, key in config['sha256'].items():
        pinned(Path(name),key)
    with zipfile.ZipFile(root/'P1/records.zip') as z:
        inventory = json.loads(z.read('inventory.json'))
    rows = [r for r in csv.DictReader((root/'index.csv').read_text('utf-8-sig').splitlines())
            if r['direction']=='P1' and r['protocol']=='core']
    require(len(rows)==10, 'roster')
    for g,row in enumerate(rows):
        path = root/row['path']
        pinned(path, inventory[row['id']]['sha256'])
        with zipfile.ZipFile(path) as z:
            for h in range(2):
                n = 2*g+h
                with np.load(io.BytesIO(z.read(f'inputs/history{h}.npz'))) as raw:
                    cam = raw['camera']
                    depth = np.load(prep/'manager'/f'{n:03}.npy',mmap_mode='r')
                    require(np.array_equal(raw['depth'],depth) and np.array_equal(depth>0,raw['valid'])
                            and np.max(abs(cam[:,1,3]-1.))<=1e-6, 'depth or camera height')
                    for i in (2*n,2*n+1):
                        with np.load(prep/'requests'/f'{i:03}.npz') as f:
                            req = dict(f)
                        data,up = calibrated(req,depth)
                        require(np.array_equal(raw['K'],req['k']) and
                                np.array_equal(np.linalg.inv(cam[-1]) @ cam,req['pose']) and
                                np.allclose(up,np.linalg.inv(cam[-1,:3,:3])[:,1],rtol=0,atol=1e-6),
                                'gravity or calibration')
                        trajectory = data['request_cv'][0,:,:3,3]
                        actual = raw['trajectory']
                        require(actual.shape[1:] == (25,2) and int((np.abs(
                            actual @ req['basis'].T-trajectory).max((1,2))<=1e-8).sum())==1,'path')


def main(root, prep, pred, out, cmd):
    require(cmd[0]=='bwrap' and '--unshare-net' in cmd, 'isolation')
    check_native(root,prep)
    rows = []
    for i in range(40):
        line = subprocess.check_output(cmd+['--ro-bind',str(prep/'requests'/f'{i:03}.npz'),'/movement.npz',
                                            '--ro-bind',str(prep/'manager'/f'{i//2:03}.npy'),'/depth.npy',
                                            '--','/env/bin/python','-B','-m',__spec__.name,'reader'])
        item = json.loads(line)
        if i%2:
            for name in item:
                require(item[name]['log']['state']==rows[-1][name]['log']['state'],'motion leak')
        rows.append(item)
        print('complete',i+1,flush=True)
    with (out/'sealed.json').open('x') as f:
        json.dump(rows,f,sort_keys=True,allow_nan=False)
    keys = json.loads((prep/'manager/keys.json').read_bytes())
    previous = json.loads(pinned(pred/'sealed.json',
                      'fba198382ba28ea63475cd3cccd1255b263f952ae8ae6164351f260560a54056'))
    totals = Counter()
    cross = [Counter() for _ in range(4)]
    for row, label, old in zip(rows,keys,previous,strict=True):
        y = label['truth']
        for name in ('current','V3'):
            r = row[name]['row']
            state = 'UNSUPPORTED' if r['unsupported'] else r['decision']
            totals[name+'_'+y+'_'+state] += 1
        for i,v in enumerate(old):
            s = v['geometry']
            tag = 'NA' if s is None else 'alarm' if s>=.5 else 'quiet'
            cross[i][y+'_'+state+'_'+tag] += 1
    with (out/'v3.json').open('x') as f:
        json.dump(dict(counts=totals, overlap=cross), f, sort_keys=True,indent=2)


if __name__ == '__main__':
    if sys.argv[1]=='reader':
        one()
    else:
        main(*map(Path,sys.argv[1:5]),sys.argv[5:])

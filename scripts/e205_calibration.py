"""D10: development calibration fixture, isolated from any movement labels."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import platform
import subprocess

import numpy as np
import pybullet as p
from wms.camera import backproject, capture


def git(*args):
    return subprocess.check_output(['git',*args],text=True).strip()


def save(path,value):
    path.write_text(json.dumps(value, allow_nan=False,indent=2)+'\n')


def fixture(client, distance):
    vis=p.createVisualShape(p.GEOM_BOX,halfExtents=[.05,12,10],physicsClientId=client)
    p.createMultiBody(0,-1,vis,[distance+.05,0,.85],physicsClientId=client)


def restore(frame, offset):
    k=frame['K'].copy()
    k[0,2]+=offset
    mask=np.zeros_like(frame['valid'])
    row=mask.shape[0]//2
    mask[row]=frame['valid'][row]
    return backproject(dict(frame,K=k,valid=mask),stride=1)['points']


def main():
    now=lambda:datetime.now(timezone.utc).isoformat()
    out=Path('outputs/E2_05_D10')/datetime.now(timezone.utc).strftime('run_%Y%m%d_%H%M%S_%f')
    raw=out/'raw'
    raw.mkdir(parents=True)
    print(out,flush=True)
    env=dict(start=now(),device='CPU',python=sys.version,numpy=np.__version__,
             platform=platform.platform(),commit=git('rev-parse','HEAD'),status=git('status','-sb'))
    config=dict(distance=[1.,2.],width=[96,192],yaw=[-25,0,25],offsets=[0.,.5],threshold=.0001,
                sensor='TinyRenderer',fov=70,near=.1,far=20)
    save(out/'config.json',config)
    (out/'commands.txt').write_text('PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -B scripts/e205_calibration.py\n')
    rows=[]
    for distance in config['distance']:
        client=p.connect(p.DIRECT)
        try:
            fixture(client,distance)
            for w in config['width']:
                for yaw in config['yaw']:
                    theta=np.deg2rad(yaw)
                    frame=capture(client,[0.,0.,.85],[np.cos(theta),np.sin(theta),.85],w,3*w//4,70,.1,20)
                    np.savez_compressed(raw/f'{distance}_{w}_{yaw}.npz',**frame)
                    for offset in config['offsets']:
                        pts=restore(frame,offset)
                        assert len(pts)==w and np.isfinite(pts).all()
                        for col,x in enumerate(pts[:,0]):
                            rows.append(dict(distance=distance,width=w,yaw=yaw,offset=offset,col=col,
                                             reconstructed=x,error=x-distance))
        finally:
            p.disconnect(client)
    assert len(rows)==3456
    with (out/'results.csv').open('x') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    metrics={}
    for offset in config['offsets']:
        for w in config['width']:
            for a in config['yaw']:
                errors=[abs(r['error']) for r in rows if r['offset']==offset and r['width']==w and r['yaw']==a]
                metrics[f'{offset}_{w}_{a}']=dict(n=len(errors),median_m=float(np.median(errors)),
                    max_m=float(max(errors)),within=sum(int(e<=config['threshold']) for e in errors))
    print(metrics)
    save(out/'metrics.json',metrics)
    save(out/'checks.json',dict(complete=True,n_rows=len(rows),frames=12))
    save(out/'environment_report.json',dict(env,end=now()))


if __name__=='__main__':
    main()

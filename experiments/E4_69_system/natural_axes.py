"""C9 management-only calibration. Export axes and consistency checks, never scene states."""
import csv
import io
import json
from hashlib import sha256
from pathlib import Path
import sys
import zipfile

import numpy as np
from .natural_data import checked
from .core import require


def calibration(root, out):
    base = root.parent/'SafeMoveBench_unified/handoff'
    t = base/'SafeMoveBench_Batch02_P0_trajectory/data'
    index = checked(root/'index.csv', '1ee9ae2a924a29c997b978701dd2e082dda2275a34511c5c163e49dfc905e75d')
    rows = [r for r in csv.DictReader(io.StringIO(index.decode('utf-8-sig')))
            if r['direction'] == 'P0' and r['subset'] == 'main']
    axes, checks, identities = [], [], []
    for r in rows:
        with zipfile.ZipFile(root/r['path']) as z:
            for a in json.loads(z.read('scoring/answers.json')):
                roles = [p['role'] for p in a['actions']]
                identities.append([a['history'], a['sha256'], roles])
                if r['protocol'] == 'mechanism':
                    sensors = []
                    for role in roles:
                        file = (t/'io'/(role+'.json')).resolve()
                        require(file.parent == (t/'io').resolve(), 'scope')
                        raw = json.loads(file.read_bytes())
                        rotation, world, cam = [np.array(raw[n]) for n in ('axis','world','cam')]
                        require(np.allclose(world@rotation[:2], cam, atol=1e-5), 'camera proposal')
                        sensors.append((rotation,world))
                    ax = sensors[0][0]
                    require(np.allclose(ax, sensors[1][0], atol=1e-5), 'mixed axes')
                    checks.append(np.stack([s[1] for s in sensors]))
                else:
                    require(r['protocol'] == 'equal_motion', 'scope')
                    file = Path(a['source']).with_suffix('.truth.npz').resolve()
                    allowed = (t, base/'SafeMoveBench_Batch02_P0_Round4/data',
                               base/'Batch03_P0_Round2/data', root.parent/'SafeMoveBench/dynamic/data')
                    require(file.parents[1] in tuple(p.resolve() for p in allowed), 'calibration root')
                    with np.load(file, allow_pickle=False) as sensor:
                        pose = sensor['sensor_world'][:49]
                    require(pose.shape == (49,4,4), 'sensor')
                    ax = np.array([[1,0,0],[0,0,-1],[0,1,0]])@pose[48,:3,:3]
                    checks.append(np.linalg.inv(pose[48])@pose)
                require(np.allclose(ax@ax.T,np.eye(3),atol=1e-5), 'basis')
                axes.append(ax)
    require(len(axes)==336, 'size')
    with (out/'axes.npz').open('xb') as f:
        np.savez(f, axis=np.array(axes), **{str(i): row for i,row in enumerate(checks)})
    with (out/'order.json').open('x') as f:
        json.dump(identities, f)
    print('axes', len(axes), sha256((out/'axes.npz').read_bytes()).hexdigest())


if __name__ == '__main__':
    calibration(*map(Path,sys.argv[1:]))

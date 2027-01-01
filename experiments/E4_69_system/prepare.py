"""Trusted manager. Never mount this directory or a scoring archive in inference."""
from pathlib import Path
import csv
import hashlib
import io
import json
import sys
import zipfile

import numpy as np
import torch

from .core import join, require

PINS = {
    'group1': 'e4231e5c1e9172f13d7a9bc8e2f1b9fc41a1f12647f564170949dde0598a00ec',
    'static1': '604cbd4e5f4e96ef73e5df560301a33ff0ffcfbd62e2df2679135dadc322cb9e',
    'density1': 'ed2c299d5998f8f4759c2204a9b85e2faecdf17c4729dcf7ed3f73df0d0f28d1',
    'trans1': 'c1cd9036a68c5f9e0e04c16121a91b6e82405ba8b777dfb34219e638ea0dda13',
}


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def project_centres(z, k, pose):
    """Transport observed centre returns to terminal cells, retaining nearest optical depth."""
    require(z.shape == (49, 30, 52), 'native grid')
    require(np.allclose(pose[24:, :3, 3], 0, atol=1e-8, rtol=0), 'translation')
    aligned = z.copy()
    y, x = np.divmod(np.arange(1560), 52)
    rays = np.stack([x*12+6, y*12+6, np.ones(1560)],-1) @ np.linalg.inv(k).T
    for i in range(24,49):
        if np.allclose(pose[i], np.eye(4), atol=1e-8, rtol=0):
            continue
        points = rays*z[i].reshape(-1,1) @ pose[i,:3,:3].T
        q = points[points[:,2]>0] @ k.T
        u,v = np.floor(q[:,:2]/q[:,2:]/12).astype(int).T
        ok = (u>=0)&(v>=0)&(u<52)&(v<30)
        depth = np.full((30,52),np.inf)
        np.minimum.at(depth,(v[ok],u[ok]),q[ok,2])
        aligned[i] = np.where(np.isfinite(depth),depth,0.)
    return aligned


def check_input(x, movement):
    cam = x['camera']
    require(cam.shape == (49, 4, 4) and np.isfinite(cam).all(), 'camera')
    rot = cam[:, :3, :3]
    require(np.allclose(cam[:, 3], [0, 0, 0, 1]) and
            np.allclose(rot.transpose(0, 2, 1) @ rot, np.eye(3), atol=1e-5, rtol=0)
            and np.allclose(np.linalg.det(rot), 1., atol=1e-5, rtol=0), 'camera frame')
    pose = np.linalg.inv(cam[-1]) @ cam
    require(movement.shape == (25, 2) and np.allclose(
        movement, np.arange(25)[:, None]/24*movement[-1], atol=1e-8, rtol=0), 'motion clock')
    # World planar coordinates are X and negative Z. Use the inverse camera linear map.
    plane = np.linalg.inv(rot[-1]) @ np.array([[1., 0.], [0., 0.], [0., -1.]])
    require(np.allclose(plane.T @ plane, np.eye(2), atol=1e-5, rtol=0), 'metric')
    k, depth = x['K'], x['depth']
    require(k.shape == (3, 3) and np.allclose(k[:2, 2], [311.5, 179.5])
            and min(k[0, 0], k[1, 1]) > 0 and depth.shape == (49, 360, 624)
            and np.isfinite(depth).all() and (depth >= 0).all()
            and np.array_equal(x['valid'], depth > 0), 'RGB-D calibration')
    return dict(k=k, pose=pose, basis=plane, action=plane @ movement[-1],
                z=project_centres(depth[:, 6::12, 6::12], k, pose))


def weights(out, jobs):
    def artifact(job, name):
        directory = Path((jobs/('m68'+job)/'run').read_text().strip())
        require((directory/'exit').read_text().strip() == '0', 'parent exit')
        meta = (directory/'done.json').read_bytes()
        require(sha(meta) == PINS[job], 'parent '+job)
        payload = (directory/name).read_bytes()
        require(sha(payload) == json.loads(meta)['files'][name], name)
        return io.BytesIO(payload)

    with np.load(artifact('group1', 'partition.npz')) as z:
        fold = z['fold'][:39]
    with np.load(artifact('static1', 'cases.npz')) as z:
        np.savez(out/'fixed.npz', **{k:z[k] for k in
                 [f'stable_{f}_{key}' for key in ('mean','weight','scale','keep') for f in range(4)]})
    for f in range(4):
        for seed in (6801, 6802, 6803):
            name = f'geometry_{seed}_{f}.pt'
            src, den = [torch.load(artifact(job, name), weights_only=True, map_location='cpu')
                        for job in ('trans1','density1')]
            for ck in (src, den):
                require((ck['seed'], ck['fold'], ck['arm']) == (seed, f, 'geometry')
                        and ck['train'] == np.flatnonzero(fold != f).tolist()
                        and ck['test'] == np.flatnonzero(fold == f).tolist(), 'fit identity')
            law = den['laws']['point']
            torch.save(dict(identity=src['state'], density=den['state'],
                            law={k:law[k].clone() for k in ('weight','bias')}), out/name)


def main(root, out, jobs):
    idx = (root/'index.csv').read_bytes()
    require(sha(idx) == '1ee9ae2a924a29c997b978701dd2e082dda2275a34511c5c163e49dfc905e75d', 'index')
    sums = (root/'SHA256SUMS').read_bytes()
    require(sha(sums) == 'b97b75374193344deef9cb6e13e2f077dbfdde078d7ab2886ed138959cf59380','control')
    arc = root/'P1/records.zip'
    require(sha(arc.read_bytes())+'  P1/records.zip' in sums.decode().splitlines(), 'P1')
    with zipfile.ZipFile(arc) as f:
        inv = json.loads(f.read('inventory.json'))
    panel = [r for r in csv.DictReader(io.StringIO(idx.decode('utf-8-sig')))
             if r['protocol']=='core' and r['direction']=='P1']
    require(len(panel)==10 and len({r['id'] for r in panel})==10, 'scope')
    for sub in ('weights','sensors','manager','requests'):
        (out/sub).mkdir()
    weights(out/'weights', jobs)
    private = []
    for g, row in enumerate(panel):
        path = root/row['path']
        require(sha(path.read_bytes()) == inv[row['id']]['sha256'], 'bundle')
        mapped = join(path)
        with zipfile.ZipFile(path) as archive:
            proof, = json.loads(archive.read('assessment/proof.json')).values()
            notes = sorted(json.loads(archive.read('notes.json')), key=lambda r:r['i'])
            for h, (_, slots, moves) in enumerate(mapped):
                raw = archive.read(f'inputs/history{h}.npz')
                with np.load(io.BytesIO(raw), allow_pickle=False) as data:
                    x = {k:data[k] for k in ('camera','depth','valid','K','rgb')}
                hashes = [sha(a.tobytes()+b.tobytes()+c.tobytes())
                          for a,b,c in zip(x['rgb'], x['depth'], x['camera'], strict=True)]
                require(proof['history'][h] == hashes and len(hashes)==49, 'ordered frame hashes')
                for j, motion in enumerate(moves):
                    req = check_input(x,motion)
                    s = 2*g+h
                    if j==0:
                        np.savez(out/'sensors'/f'{s:03}.npz', rgb=x['rgb'], camera_cv=req['pose'],
                                 K_rgb=req['k'], t_s=np.arange(49)/24.)
                        np.save(out/'manager'/f'{s:03}.npy', x['depth'])
                    note = notes[2*h+j]
                    # Post-issue data is checked by the manager only, never used by the reader.
                    post = archive.read(note['file'])
                    require(sha(post)==note['sha'], 'post digest')
                    with np.load(io.BytesIO(post)) as logged:
                        tick, body = logged['tick'], logged['body']
                        require(len(tick)>1 and np.array_equal(tick, np.arange(len(tick)))
                                and np.allclose(logged['t_s'],tick/24.,atol=1e-7,rtol=0)
                                and np.allclose(body-body[0],motion[tick],atol=1e-6,rtol=0),
                                'scored prefix timeline')
                    require(note['label'] in ('BLOCK','FREE'), 'protocol')
                    private.append(dict(group=g, history=h, slot=int(slots[j]), action=j,
                                        sensor=s, truth=note['label'], fingerprint=sha(raw)))
                    np.savez(out/'requests'/f'{len(private)-1:03}.npz', **req)
        print('bound group',g,flush=True)
    with (out/'manager/keys.json').open('x') as f:
        json.dump(private,f)
    with (out/'sensors/index.json').open('x') as f:
        print(json.dumps({p.stem:sha(p.read_bytes()) for p in (out/'sensors').glob('*.npz')},
                         sort_keys=True),file=f)


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))

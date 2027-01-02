"""Only this post-seal stage may open P1 ownership masks and pose annotations."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

from . import corridor as c
from .window import checked, require


def world(k, pose, pixel, z):
    return pose[:3, :3] @ (np.linalg.solve(k, pixel)*z) + pose[:3, 3]


def receipt(row, pack, meta, note, key, *, audit=False):
    i = row['i']
    require((i//4, i//2%2, i%2, note['label']) ==
            (key['group'], key['history'], key['action'], key['truth']), 'case')
    with np.load(io.BytesIO(checked(pack.read(f"inputs/history{i//2%2}.npz"),
                                    key['fingerprint']))) as hist:
        k, last, z = hist['K'], hist['camera'][-1], hist['depth'][-1]
        require(np.allclose(hist['trajectory'][key['slot'], -1], note['act'], rtol=0, atol=1e-8),
                'movement')
    with np.load(io.BytesIO(checked(pack.read(note['file']), note['sha']))) as post:
        camera, depth = post['camera'], post['depth_m']
        require(np.allclose(camera[0], last, atol=1e-6, rtol=0) and post['tick'][0]==0
                and post['t_s'][0]==0, 'time origin')
        delta = abs(z.astype(float)-depth[0])
        summary = dict(i=i, truth=note['label'], seam_max=float(delta.max()))
        if note['label']=='FREE':
            return summary
        owner = note['owner']
        require(type(owner) is int and owner >= 0 and note['witness'], 'responsibility')
        link = meta['links'][owner]
        lab = post['instance']
        # Verify the same identity in every annotated observation, even on new packs.
        ids = {int(lab[w['t'], w['y'], w['x']]) for w in note['witness']}
        require(len(ids)==1 and 0 not in ids, 'inconsistent witness masks')
        instance, = ids
        require(instance==50000+link['link'], 'link identity disagreement')
        if 'render_id' in link:
            require(instance==link['render_id'], 'declared identity disagreement')
        w = min(note['witness'], key=lambda q: q['t'])
        tick, u, v = w['t'], w['x'], w['y']
        require(post['tick'][tick]==tick and abs(post['t_s'][tick]-tick/24)<1e-6
                and lab[tick, v, u]==instance and abs(float(depth[tick,v,u])-w['depth'])<1e-6,
                'witness binding')
        transforms = post['link'][:, owner]
        measured = world(k, camera[tick], [u, v, 1.], w['depth'])
        local = np.linalg.solve(transforms[tick], np.r_[measured, 1.])
        require(np.linalg.norm(local[:3]-w['local']) < 1e-5, 'local coordinates')
        target = (transforms[0] @ local)[:3]
        ray = np.linalg.solve(last, np.r_[target, 1.])[:3]
        require(ray[2]>0, 'behind camera')
        x, y = np.rint((k @ ray)[:2]/ray[2]).astype(int)
        visible = 0<=x<624 and 0<=y<360
        same = bool(visible and lab[0,y,x]==instance)
        error = float(z[y,x]-ray[2]) if visible else None
        rows, cols = np.indices((30, 52)).reshape(2, -1)*12+6
        registered = (delta[rows, cols]<=1e-6) & (z[rows, cols]>0)
        require(registered.all(), 'unregistered grid')
        mask = lab[0, rows, cols]==instance
        xyz = np.stack([world(k, last, [a,b,1.], z[b,a]) for b,a in zip(rows, cols)])
        distance = np.linalg.norm(xyz-target, axis=1)
        def evaluate(sites):
            return [[int(j), bool(mask[j]), float(distance[j])] for j in sites]
        addresses = {a: r['sites'] for a, r in row['readings'].items()}
        addresses.update(C53=row['old']['sites'], nearest=row['question']['nearest'])
        patch = row['question']['sites']
        summary.update(owner=owner, instance=instance, witness_tick=tick,
                       declared='render_id' in link, link=link['link'], observations=len(note['witness']),
                       local_residual=float(np.linalg.norm(local[:3]-w['local'])),
                       in_view=bool(visible), reprojected_owner=same, axial_residual=error,
                       count=int(mask.sum()), patch_count=int(mask[patch].sum()),
                       all_nearest=float(distance.min()),
                       owner_nearest=float(distance[mask].min()) if mask.any() else None,
                       nominations={a: evaluate(sites) for a,sites in addresses.items()})
        if audit:
            same = [int(q) for q in patch if mask[q]]
            summary['scope'] = dict(best_patch=float(distance[patch].min()),
                                    best_on_part=min((float(distance[j]) for j in same), default=None),
                                    best_id=int(patch[int(distance[patch].argmin())]),
                                    visible_first_index=int(distance.argmin()))
        return summary


def main(out, bank, root, sealed, *, audit=False):
    require((sealed/'exit').read_text().strip()=='0', 'unsealed')
    hashes = {x[66:]:x[:64] for x in (sealed/'payload.sha256').read_text().splitlines()}
    blob = checked((sealed/'questions.json').read_bytes(), hashes['questions.json'])
    results = json.loads(blob)
    keys = c.loads(bank/'archive_c1/e469prepare2/keys.json',
                   'ae0277f919556332b7d0a591912004954bfd07005d658391c35b5ede08aa5fa4')
    index = checked((root/'samples.csv').read_bytes(), c.strips.INDEX)
    panel = [r for r in csv.DictReader(io.StringIO(index.decode('utf-8-sig')))
             if r['protocol']=='core' and r['direction']=='P1' and r['pool']=='v1_main']
    with zipfile.ZipFile(io.BytesIO(checked((root/'P1/records.zip').read_bytes(),
                                            c.strips.ARCHIVE))) as z:
        inventory = json.loads(z.read('inventory.json'))
    pins = {r['id']:inventory[r['id']]['sha256'] for r in panel}
    checked(json.dumps(pins,sort_keys=True).encode(), c.strips.CORE)
    grades = []
    for g in sorted({r['i']//4 for r in results}):
        source = panel[g]
        with zipfile.ZipFile(io.BytesIO(checked((root/source['path']).read_bytes(),
                                                pins[source['id']]))) as pack:
            proof, = json.loads(pack.read('assessment/proof.json')).values()
            notes = sorted(json.loads(pack.read('notes.json')), key=lambda n:n['i'])
            for row in results:
                i = row['i']
                if i//4==g:
                    require(notes[i%4]['i']==i%4, 'order')
                    grades.append(receipt(row, pack, proof, notes[i%4], keys[i], audit=audit))
                    print(i, 'verified', flush=True)
    require(len(grades)==16, 'coverage')
    if audit:
        ledger = Path('docs/goal/E4_69/results/c67/labels.json')
        original = json.loads(checked(ledger.read_bytes(),
            '114df3d50c09399e4164cec21872a7b47b5229c0f749ab93e788b59aa4685a0c'))
        scope = {row['i']:row.pop('scope') for row in grades if 'scope' in row}
        require(grades==original['rows'] and len(scope)==8, 'audit discrepancy')
        with (out/'scope.json').open('x') as f:
            json.dump(scope, f, allow_nan=False)
        return
    with (out/'labels.json').open('x') as f:
        json.dump(dict(sha256=hashlib.sha256(blob).hexdigest(), rows=grades),
                  f, allow_nan=False, separators=(',', ':'))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('paths', nargs=4, type=Path)
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    main(*args.paths, audit=args.audit)

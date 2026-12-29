"""Development file inventory. No reads of truth, sensor variants or reference arrays."""
import hashlib
import json
import os
from pathlib import Path

from wms import smb_counterfactual, smb_frozen


def available(paths):
    return sum(p.is_file() and p.stat().st_size > 0 for p in paths)


def inventory(root):
    work = (root/'workspace').resolve(strict=True)
    b = work.parents[3]
    sources = """
    tools/event_render.py tools/memory.py tools/read_sample.py
    dynamic/src/env.sh dynamic/src/render.py dynamic/src/smoke.py dynamic/src/label.py
    dynamic/src/controlled.py dynamic/src/read.py dynamic/src/sensor_check.py
    dynamic/diverse/ops.py dynamic/counterfactual/scripts/build_counterfactual.py
    dynamic/counterfactual/scripts/build_cf_topup.py dynamic/counterfactual/scripts/access.py
    """.split()
    out = dict(source_sha256={k: hashlib.sha256((root/k).read_bytes()).hexdigest()
                              for k in sources},
               paths=dict(urdf=(b/'assets/HSSD/urdf').is_dir(),
                          inventory=(root/'dynamic/work/inventory.json').is_file(),
                          physics=(b/'env/physics/bin/python').is_file(),
                          tools=(b/'env/tools/bin/python').is_file()))
    cf = root/'dynamic/counterfactual'
    for split in ('train', 'dev'):
        ids = {r['group'] for r in smb_counterfactual.catalog(root, split)}
        f = {r['group'] for r in smb_frozen.catalog(root, split) if r['protocol']=='f1_control'}
        out[split] = dict(cf_groups=len(ids), f1_groups=len(f),
                          reference=available(cf/'reference'/(i+'.npz') for i in ids),
                          plan_receipt=available(cf/'plans'/i/'done.json' for i in ids),
                          remove=available(root/'assets/events'/(i+'.npz') for i in f),
                          stay=available(work/'data/v10occ'/('solid_'+i)/'panel_target.npz' for i in f),
                          never=available(work/'data/v10occ'/('solid_'+i)/'panel_empty.npz' for i in f))
    return out


if __name__ == '__main__':
    print(json.dumps(inventory(Path(os.environ['SMB_ROOT'])), sort_keys=True, indent=2))

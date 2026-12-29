"""Trusted SafeMoveBench frozen adapter. Only numerical arrays leave the loader."""
import csv
import hashlib
import io
from pathlib import Path
import subprocess

import numpy as np

from .safemove import require


_LEDGER = '523acc6743817b1a7152294be30b9eac8d994eee51ead7dfff28d1e8a9546c29'
_DECODE = 'ca18e7fb64d00a175e2cf22f903071405a63f6dbaa8289fa091d00be054b2be8'
# Hash the launcher, project reader modules and the two backing request maps.
# Relative paths through the workspace symlink must retain their .. components.
_READER = '09f58e2c990fb8a697cf40c0d6741424387423f771f904b297f0be5d2ad3b998'
_FILES = """
run.sh tables/event_inputs.csv tools/f3.py tools/geometry.py tools/memory.py
tools/paper_read.py tools/read_sample.py tools/smb_core.py
workspace/../cpu3/common.py workspace/paths7.py workspace/read7.py
workspace/tables/V12_private.csv workspace/ue7.py workspace/ueplus_read.py
workspace/v10_fetch.py workspace/v11_bank.py workspace/v11_fetch.py workspace/v11_run.sh
workspace/v12_equal.py workspace/v12_extra.py workspace/v12_f3.py workspace/v12_fields.py
workspace/v12_io.py workspace/v12_read.py workspace/v12_sensors.py
workspace/v8_freeze.py workspace/v8_pairs.py workspace/v8_read.py
workspace/v9_fetch.py workspace/v9_history.py workspace/v9_transfer.py
workspace/../../src/base.py workspace/../../src/adapter.py workspace/../cpu2/src/protocol.py
""".split()
_CONTROLS = {'uncertainty_only': 25, 'never_seen_control': 25, 'reveal': 49}
_BASE = {'rgb', 'camera_cv', 'K_rgb', 't_s', 'query_index', 'request_cv', 'request_index'}


def _rows(path, pin):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == pin, 'frozen manifest changed: ' + path.name)
    return csv.DictReader(io.StringIO(data.decode('utf-8-sig')))


def catalog(root: Path, split: str) -> list[dict]:
    """Enumerate eligible requests. Metadata is private to the scheduler."""
    require(split in ('train', 'dev'), 'frozen split')
    result = []
    for r in _rows(Path(root)/'tables/paper_access.csv', _LEDGER):
        if r['split'] != split or r['paper_candidate'] != '1' or r['excluded']:
            continue
        q = r['paper_use']
        if r['use'] == 'main' and q == 'main_'+split:
            protocol = 'main'
        elif r['use'] == 'controlled' and r['family'] == 'F1' and q in _CONTROLS:
            protocol = 'f1_control'
        else:
            continue
        result.append(dict(trial=r['trial'], group=r['id'], scene=r['unit'], protocol=protocol,
                           family=r['family'], split=split, source=r['source'], queue=q))
    require(len({r['trial'] for r in result}) == len(result), 'duplicate frozen trial')
    return result


def _check_main(root, trial, x):
    # Match the numerical hashes emitted by the upstream tools/audit.py.
    ref, = [row for row in _rows(root/'tables/decode.csv', _DECODE) if row['trial'] == trial]
    command = x['actions_m'] if 'actions_m' in x else x['command_m']
    arrays = dict(rgb=x['rgb'], pose=x['camera_cv'], clock=x['t_s'], intrinsics=x['K_rgb'],
                  command=command.reshape(-1, 3))
    if 'depth_m' in x:
        arrays['d'] = x['depth_m']
        require(('depth_uv' in x) == bool(ref['uv']), 'frozen depth registration')
        if 'depth_uv' in x:
            arrays['uv'] = x['depth_uv']
    for field, a in arrays.items():
        require(hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest() == ref[field],
                'decoded frozen input differs: ' + field)


def _read(root, row, depth):
    digest = hashlib.sha256()
    for name in sorted(_FILES):
        digest.update(name.encode()+b'\0'+hashlib.sha256((root/name).read_bytes()).digest())
    require(digest.hexdigest() == _READER, 'frozen reader changed')
    cmd = ['/bin/bash', 'run.sh', 'paper_read.py', row['trial'], '--protocol', row['queue'],
           '--split', row['split'], '--mode', 'native']
    if depth:
        cmd.append('--depth')
    # Use the dataset's own interpreter without injecting its modules into LECS.
    result = subprocess.run(cmd, cwd=root, stdout=subprocess.PIPE, check=True)
    with np.load(io.BytesIO(result.stdout), allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def load(root: Path, row: dict, *, depth: bool) -> dict[str, np.ndarray]:
    """Read the native, query-anchored numeric stream with its full proposed path."""
    root = Path(root).resolve(strict=True)
    require(type(depth) is bool, 'frozen depth option')
    require(row in catalog(root, row['split']), 'unapproved frozen request')
    x = _read(root, row, depth)
    required = _BASE | ({'depth_m', 'valid'} if depth else set())
    allowed = required | {'command_m', 'actions_m', 'path_m', 'prefix_m', 'fractions', 'yaw_deg'}
    if depth:
        allowed.add('depth_uv')
    require(required <= x.keys() <= allowed and ('command_m' in x) != ('actions_m' in x),
            'frozen field boundary')
    require(all(isinstance(v, np.ndarray) and v.dtype.kind in 'buif' for v in x.values()),
            'nonnumeric frozen input')
    if row['protocol'] == 'main':
        _check_main(root, row['trial'], x)
    else:
        # The provider checks its event fingerprint on the actual prefix before export.
        require(len(x['rgb']) == _CONTROLS[row['queue']], 'unexpected F1 prefix')
    return x

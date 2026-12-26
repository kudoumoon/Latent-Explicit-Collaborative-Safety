"""Refuse the remainder unless the one-history engineering gate is complete."""
import json
import math
from pathlib import Path
import sys

from wms.safemove import require
from .physical import verify_input
from .prepare import sha, save


def verify_pilot(prep, pilotprep, pilot):
    source = verify_input(prep)
    for p in (pilotprep, pilot):
        require((p/'exit').read_text().strip() == '0', 'pilot exit')
    trial = json.loads((pilotprep/'private.json').read_bytes())
    done = json.loads((pilotprep/'done.json').read_bytes())
    require(sha(pilotprep/'private.json') == done['mapping']
            and sha(pilotprep/'vision/index.json') == done['vision'], 'pilot inputs')
    dispatch = json.loads((prep/'private.json').read_bytes())['000']
    require(trial['trial'] == dispatch['trial'] and trial['split'] == dispatch['split'] == 'train',
            'training membership')
    index = json.loads((prep/'vision/index.json').read_bytes())
    capture = json.loads((pilot/'done.json').read_bytes())
    require(capture['input'] == done['vision'] and (capture['start'], capture['end']) == (0, 1)
            and capture['records'] == {'000': sha(pilot/'000.json')}, 'pilot manifest')
    item = json.loads((pilot/'000.json').read_bytes())
    require(item['source'] == index['000'] == sha(prep/'vision/000.npz')
            == sha(pilotprep/'vision/000.npz') and item['native_repeat'] and item['slots'] == 13
            and item['index'] == '000' and item['frame_ids'] == list(range(0, 49, 4))
            and sha(pilot/'000.pt') == item['sha'], 'pilot identity')
    used = max(json.loads(line)['used'] for line in (pilot/'nvml.jsonl').read_text().splitlines())
    require(used > 0 and 0 < item['peak_allocated'] <= item['peak_reserved'], 'monitor')
    peak = math.ceil(max(item['peak_reserved'], used)/2**20)
    require(peak <= 29696, 'engineering memory limit')
    cap = min(29696, peak+2048)
    return dict(source=source, pilot=sha(pilot/'done.json'), peak=peak, cap=cap, start=cap+1536)


def verify_weights(root, metadata, manifest, pilot):
    expected = metadata.read_text().splitlines()
    files = [line.split('  ') for line in manifest.read_text().splitlines()]
    require(len(expected) == len(files) == 3, 'weight count')
    log = (pilot/'log').read_text().splitlines()
    for raw, (digest, name) in zip(expected, files):
        s = (root/name).stat()
        require(s.st_ctime_ns < int(float((metadata.stat().st_mtime))*1e9)
                and list(map(int, raw.split())) ==
                [s.st_dev, s.st_ino, s.st_size, int(s.st_mtime), int(s.st_ctime)]
                and len(digest) == 64 and name+': OK' in log, 'weight changed')
    return sha(manifest)


if __name__ == '__main__':
    prep, pilotprep, pilot, out, root, metadata, current, tested = map(Path, sys.argv[1:])
    gate = verify_pilot(prep, pilotprep, pilot)
    require(sha(current) == sha(tested), 'manifest changed')
    gate['weights'] = verify_weights(root, metadata, current, pilot)
    save(out/'admission.json', gate)
    print(gate['cap'], gate['start'])

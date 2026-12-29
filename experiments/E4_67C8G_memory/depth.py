"""Export the old 32x32 depth blocks only. Run with the trusted V11 launcher."""
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.E4_66_admission.run import digest, sha
from experiments.E4_67C2_local.geometry import check


def blocks(depth):
    """Address order is slot, tile row, tile column. Preserve all source pixels."""
    check(depth.ndim == 3 and depth.shape[1:] == (480, 832) and len(depth) in (29, 45),
          'V11 frame extent')
    old = depth[4:len(depth)-13:4].astype(np.float64)
    check(np.isfinite(old).all() and (old >= 0).all(), 'invalid measured depth')
    return old.reshape(-1, 15, 32, 26, 32).transpose(0, 1, 3, 2, 4).reshape(-1, 32, 32)


def histogram(tiles):
    """C2 depth bins [0,4 m), >=4 m, and missing pixels in the final bin."""
    values = tiles.reshape(len(tiles), 1024)
    bins = np.floor(np.minimum(values, 4.)*20).astype(np.int64)
    bins[values == 0] = 81
    bins += 82*np.arange(len(tiles))[:, None]
    return np.bincount(bins.ravel(), minlength=82*len(tiles)).reshape(-1, 82)/1024


def confirm(tiles, path, pin):
    check(sha(path) == pin, 'C2 fingerprint')
    with np.load(path, allow_pickle=False) as data:
        check(np.array_equal(histogram(tiles), data['hist']), 'C2 depth histogram')


def main(out):
    check(out.is_absolute() and Path.cwd() == Path(os.environ['V7']), 'V11 launcher')
    root = ROOT/'outputs'
    reader = root/'E4_66_admission/run_20261224_045523_691096/reader.json'
    prep = root/'E4_66C_hy/run_20261224_081450_112136'
    targets = root/'E4_67CR_inventory/run_20261224_154221_844467/targets.jsonl'
    geom = root/'E4_67C2_local/run_20261224_171545_912237'
    check(sha(reader) == '4b989b9846f96b00f12a63c394337dbe0ad8af092d9eccf3b624639abdba8ca4'
          and sha(prep/'private.json') == '3e8cc8769c31af37bff5c07b6bdd5dc2400e9909fc9294b4b0bb053ddec59bdf'
          and sha(prep/'panel.json') == '56f53e08c1b7f8569580e61ad5a4d2c4160ecf7205e910f31df0065c3d979375'
          and sha(targets) == 'e35f5e17d748dc7849fe3611bba0c9d2d736ffcd454599f26b73c979999460ed'
          and sha(geom/'index.json') == 'd6243e437a68363c1dce1835c0a61fd58dc131aaf6343f12e0f2f54d381eac9e',
          'upstream evidence')
    for file, pin in json.loads(reader.read_bytes()).items():
        check(sha(Path(os.environ['B'])/file) == pin, 'reader integrity')
    sys.path.insert(0, os.environ['V7'])
    import v11_fetch
    v11_fetch.roster()
    private = json.loads((prep/'private.json').read_bytes())
    panel = json.loads((prep/'panel.json').read_bytes())['inputs']
    # Project only the depth digest from the pinned receipt, without parsing outcomes.
    pins = [re.findall(rb'"depth":\s*"([0-9a-f]{64})"', line)
            for line in targets.read_bytes().splitlines()]
    check(len(private) == len(panel) == len(pins) == 125, 'panel')
    gi = json.loads((geom/'index.json').read_bytes())
    check(len(gi) == 51 and sum(x['split'] == 'train' for x in gi.values()) == 28, 'scope')
    index = {}
    for key in sorted(gi):
        j = int(key)
        m, source = private[j], gi[key]
        check(m['split'] == source['split'] and m['split'] in ('train', 'dev')
              and m['source'] != 'UE' and panel[j]['file'] == source['source'], 'identity')
        d = v11_fetch.fetch(m['trial'], depth=True, last=False)['depth_m']
        check(list(d.shape) == panel[j]['shape'] and pins[j] == [digest(d).encode()],
              'native depth')
        tiles = blocks(d)
        confirm(tiles, geom/(key+'.eval.npz'), source['evaluation'])
        path = out/(key+'.npy')
        with path.open('xb') as f:
            np.save(f, tiles, allow_pickle=False)
        index[key] = dict(sha=sha(path), source=source['source'], dtype=str(d.dtype))
        print('verified', key, len(tiles), d.dtype, flush=True)
    with (out/'index.json').open('x') as f:
        json.dump(index, f, sort_keys=True, allow_nan=False)


if __name__ == '__main__':
    main(Path(sys.argv[1]))

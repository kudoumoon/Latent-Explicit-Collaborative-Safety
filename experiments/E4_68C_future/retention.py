"""Same-snapshot extension. Rank writes by the two independent outputs only."""
from pathlib import Path
import sys

import numpy as np

from experiments.E4_67C11_value.intake import digest, dump
from experiments.E4_68B_value import memory
from . import dispatch


def proposals(row):
    """Conditional q is not an unconditional measure of the chance of a repair."""
    p = row['risk'][..., 1:, None]
    q = row['q'][..., 1:, :]
    return {'joint': p*q, 'onlyq': q, 'risk': np.broadcast_to(p, q.shape)}


def main(out, root, cache, seg, labels, *pairs):
    models, pins = dispatch.load(root, pairs)
    values = {kind+'_'+name: {'value': x} for name, row in models.items()
              if name[:-4] in ('split', 'clearance', 'pixels', 'geometry', 'none', 'delta')
              for kind, x in proposals(row).items()}
    result, files = memory.run(out, root, cache, seg, labels, values)
    result['scope'] = ('Offline what-if extensions. Read risk and q of .6 and .8 at fixed origin. '
                       'No actual movement. Cost unit: depth tile, network FLOPs excluded. '
                       'Risk alone uses radius and ID for ties. No future predictor in the policy.')
    print(dump(out/'done.json', dict(script=digest(__file__), parent=digest(memory.__file__),
          models=pins, files=files, summary=dump(out/'summary.json', result))), flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:6]), *sys.argv[6:])

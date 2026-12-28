"""Prespecified follow-up seeds. Each invocation is isolated in a fresh process."""
from pathlib import Path
import sys

from wms.safemove import require
from . import fit


if __name__ == '__main__':
    out, device, seed, *parents = sys.argv[1:]
    require(seed in ('2402', '2403') and len(parents) == 4, 'replication roster')
    fit.SEED = int(seed)
    fit.main(Path(out), 'cf', device, *parents)

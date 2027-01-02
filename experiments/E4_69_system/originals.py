"""C11 original-request training contrast, with no evaluation features from peers."""
from pathlib import Path
import sys

from .residential import diverse, fit


if __name__ == '__main__':
    out, m, k = map(Path, sys.argv[1:])
    x, y, folds = diverse(m, k)
    x['path'] = x['path'][:, :1]
    fit(out, x, y[:, :1], folds)

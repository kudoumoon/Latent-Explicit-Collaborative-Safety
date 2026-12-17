"""Offline explicit baselines and swept-body labels. Run independently of HY."""
import json

import numpy as np

from .scene import explicit


def scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def main():
    for seed in range(40201, 40213):
        for world in 'OLR':
            row = dict(seed=seed, world=world, **explicit(seed, world))
            print(json.dumps(row, allow_nan=False, default=scalar), flush=True)


if __name__ == '__main__':
    main()

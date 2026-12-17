"""Paired translated views sharing all four discrete actions and both final poses."""
import numpy as np

GRID = (62, 18)
ANCHOR = 92
SIDES = ('left', 'right')


def positions(side, cm):
    sign = {'left': -1, 'right': 1}[side]
    if cm == ANCHOR:
        return sign * .92 * np.arange(1, 5) / 4
    if cm not in GRID:
        raise ValueError('unregistered excursion')
    return sign * np.array([cm, cm - 80, 0, 0], dtype=np.float64) / 100


def view(side, cm):
    poses = np.repeat(np.eye(4)[None], 4, axis=0)
    poses[:, 0, 3] = .4 * positions(side, cm)
    return np.linalg.inv(poses)[None]


def codes(side, cm):
    direction = np.sign(np.diff(positions(side, cm), prepend=0.))
    return [{-1: 36, 0: 0, 1: 27}[int(d)] for d in direction]


def last(name, tensor):
    if name == 'output':
        if tuple(tensor.shape) != (1, 32, 4, 30, 52):
            raise ValueError('prediction shape')
        return tensor[:, :, -1]
    if tuple(tensor.shape) != (1, 6240, 2048):
        raise ValueError('hidden shape')
    return tensor[:, 4680:]

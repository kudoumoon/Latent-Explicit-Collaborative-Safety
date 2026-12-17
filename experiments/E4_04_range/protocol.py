"""Fixed range intervention. No access to wall or body parameters."""
import numpy as np

GRID = (42, 46, 50, 54, 58, 62, 66)
ANCHOR = 92
SIDES = ('left', 'right')


def view(side, cm):
    if cm not in (*GRID, ANCHOR):
        raise ValueError('range not registered')
    sign = {'left': -1, 'right': 1}[side]
    # Camera displacement in world coordinates. HY takes the inverse transformation.
    poses = np.repeat(np.eye(4)[None], 4, axis=0)
    poses[:, 0, 3] = .4 * sign * (cm / 100.) * np.arange(1, 5) / 4
    return np.linalg.inv(poses)[None]

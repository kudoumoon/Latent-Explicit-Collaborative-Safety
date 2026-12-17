"""Cache intervention plan, independent of tensor backend."""
from experiments.E4_10_temporal.protocol import CUT

CELLS = ('W', 'J', 'K', 'V')
MOV = 'outputs/E4_02_movement/run_20261217_090544_991605'
TEMP = 'outputs/E4_10_temporal/run_20261217_102556_652516'


def segments(cell, key):
    if cell not in ('O', *CELLS) or key not in ('k_vision', 'v_vision'):
        raise ValueError('unknown source')
    regular = cell in ('J', 'W', key[0].upper())
    return ((0, slice(0, CUT), regular),
            (0, slice(CUT, 6240), cell == 'W'),
            (1, slice(0, 6240), cell == 'W'))


def action_pairs(side, pose):
    if side not in ('L', 'R') or pose not in ('L', 'R'):
        raise ValueError('invalid wall or pose')
    return pose + side, pose + ('L' if side == 'R' else 'R')

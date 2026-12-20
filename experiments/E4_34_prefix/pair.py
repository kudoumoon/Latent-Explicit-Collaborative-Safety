"""Index natural and crossed histories, leaving the far side unchanged."""
from experiments.E4_29_increment.run import SIDES, WORLDS, check


def toggle(world, side):
    check(world in WORLDS and side in SIDES, 'world')
    return WORLDS[WORLDS.index(world) ^ (1 if side == 'left' else 2)]

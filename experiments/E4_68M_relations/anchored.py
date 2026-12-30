"""M6. Can a history-independent reference protect small local changes from reweighting?"""
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from .curve_model import Curve


class Anchored(Curve):
    """Use the same field weights. Keep only terminal geometry in its priority read."""

    def encode(self, h, obs, index, weight):
        values = super().encode(h, obs, index, weight)
        # F.geometry ends each slot with eight historical depth and validity terms.
        # Channels 5 and 7 at the last slot are zero (self-difference and age).
        # Never pass recent changes, HY, or incoming edges to the priority calculation.
        now = obs[:, -1, :, :8]
        static = F.pad(now, (0, self.field[0].in_features-now.size(-1)))
        priority = self.field(static)[..., :1]
        return torch.cat((priority, values[..., 1:]), -1)


if __name__ == '__main__':
    from . import curve_exchange, curve_fit
    task = {'train': curve_fit.main, 'exchange': curve_exchange.main}[sys.argv[1]]
    task(*map(Path, sys.argv[2:]), network=Anchored)

"""One candidate's read-only shortlist. Only the controller interprets physical results."""
from enum import Enum
import torch


class Reply(Enum):
    UNKNOWN = 0       # no usable observation, expired, or occluded
    CHECKED_MISS = 1  # usable measurement, no direct support for this segment
    REFUTED = 2       # explicit validator refuted this local hypothesis
    PROVED = 3        # validator established an applicable strict collision


class Review:
    """Consume up to four selected site replies, leaving the shared history untouched."""

    @torch.no_grad()
    def __init__(self, model, inputs):
        if inputs['mask'].shape[:2] != (1, 1):
            raise ValueError('one candidate per state')
        self.model = model
        self.mask = inputs['mask'].clone()
        self.risk, self.first, self.state = model(**inputs)
        self.queried = torch.zeros_like(self.mask)
        self.missed = torch.zeros_like(self.mask)
        self.refuted = torch.zeros_like(self.mask)
        self.proved = False
        self.pending = None

    @torch.no_grad()
    def request(self):
        if self.pending is not None:
            raise RuntimeError('reply required')
        can = self.mask & ~self.queried
        if self.proved or not can.any() or self.queried.sum() >= 4:
            return None
        values = self.model.conditional(self.first, self.state, self.missed)
        if not torch.isfinite(values).all():
            raise FloatingPointError('nonfinite review score')
        self.pending = int(values.masked_fill(~can, -torch.inf).argmax())
        return self.pending

    def accept(self, index, reply):
        if self.pending is None or index != self.pending or not isinstance(reply, Reply):
            raise ValueError('unrequested site or invalid physical reply')
        self.queried[..., index] = True
        if reply in (Reply.CHECKED_MISS, Reply.REFUTED):
            self.missed[..., index] = True
        if reply == Reply.REFUTED:
            self.refuted[..., index] = True
        if reply == Reply.PROVED:
            self.proved = True
        self.pending = None

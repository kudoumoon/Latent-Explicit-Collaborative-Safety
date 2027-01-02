"""Offline T3 adapter for one static sweep family and one physical reread."""
from dataclasses import dataclass
import numpy as np

from .coordination import decide
from .review_scope import Scope, nominate
from .static_prefix import StaticPrefix
from .v4 import Proof


@dataclass(frozen=True)
class Review:
    scope: Scope
    keys: tuple[str, ...]
    before: tuple[Proof, ...]
    triggers: tuple[bool, ...]
    tile: int | None

    @property
    def receipt_key(self):
        if self.tile is None:
            raise ValueError("no purchase")
        return f"{self.scope.request}/{self.tile}"


def issue(scope, before, *, alerts, conflicts, affinity):
    """The scope ID binds snapshot, pose, sweep origin and direction.

    Three ordered actions of lengths 0.4, 0.6, 0.8 m. No feedback from the
    proposed motions. The controls must supply authoritative physical receipts.
    """
    keys = tuple(f'{scope.request}/{j}' for j in range(3))
    if (len(before) != 3 or any(not isinstance(p, Proof) for p in before)
            or tuple(p.request for p in before) != keys
            or tuple(p.state == "PASS" for p in before) != scope.passed
            or any(x.shape != (3,) or x.dtype.kind != "b" for x in (alerts, conflicts))):
        raise ValueError("request alignment")
    triggers = tuple(map(bool, (alerts | conflicts) & np.asarray(scope.passed)))
    tile = scope.tiles[nominate(scope, affinity)] if any(triggers) else None
    return Review(scope, keys, tuple(before), triggers, tile)


def settle(order, receipt, *, timely, applicable):
    """Only the verifier supplies applicability for each original prefix.

    An unanswered required review cannot finalize a provisional PASS. A timely
    nonhit preserves the original physical result, never creating a new PASS.
    """
    if (type(timely) is not bool or applicable.shape != (3,) or applicable.dtype.kind != "b"
            or (receipt is not None and (not isinstance(receipt, StaticPrefix)
                or receipt.scope != order.receipt_key))):
        raise ValueError("unbound receipt")
    results = []
    for j, (key, prior, length) in enumerate(zip(order.keys, order.before, (.4, .6, .8), strict=True)):
        valid = receipt is not None and bool(applicable[j]) and timely
        proof = prior
        if order.triggers[j] and not valid:
            proof = Proof(key, 'UNKNOWN', 'missing_review')
        elif prior.state == 'PASS' and valid and receipt.supports(
                order.receipt_key, length, applicable=True):
            proof = Proof(key, 'REJECT', 'measured_prefix')
        results.append(decide(key, proof, timely=timely))
    return tuple(results)

"""Direct source admission for immutable, registered LECS observations.

The backing reader belongs to a single world snapshot. Eviction does not
manufacture observations. Recalled coordinates may request a measurement only.
"""
from dataclasses import dataclass
from math import isfinite
import numpy as np

from .v4 import Movement, SpatialMemoryV4

FRAMES = (24, 36, 42, 48)
CELLS = 30 * 52


def first(scores):
    if not scores or not all(isfinite(v) and 0 <= v <= 1 for v in scores):
        raise ValueError("invalid risk")
    return max(range(len(scores)), key=scores.__getitem__)


def address(frame, cell):
    if type(frame) is not int or frame not in FRAMES or type(cell) is not int or not 0 <= cell < CELLS:
        raise ValueError("invalid source")
    return FRAMES.index(frame)*CELLS+cell


def nominations(signal):
    sites = signal['history']
    all_sites = set(signal['soft_sites']+[signal['hard_site']]+signal['seed_sites'])-{None}
    if {str(j) for j in all_sites} != set(sites):
        raise ValueError("missing source group")
    keys = []
    for j in sorted(all_sites):
        group = sites[str(j)]
        if tuple(q['frame'] for q in group) != FRAMES[:-1]:
            raise ValueError("incomplete history")
        keys.append(address(48,j))
        keys.extend(address(q['frame'],q['cell']) for q in group)
    return keys


@dataclass(frozen=True)
class Cue:
    slot: int
    xyz: tuple
    status: str

    @property
    def tick(self):
        return FRAMES[self.slot//CELLS]

    def insert(self, memory, snapshot):
        # Capture age and unknown speed are preserved even on a cache hit.
        memory.surface(str(self.slot), self.xyz, source=f'{snapshot}/{self.tick}',
                       sampled=self.tick/24, available=2., speed=None, persistent=False, error=.01)


class HistoryIndex:
    """Bounded FIFO and a packed address map, without a copy of the depth grid."""
    def __init__(self, snapshot, k, rotation, reader, capacity=256):
        if (not isinstance(snapshot,str) or not snapshot.strip() or k.shape!=(3,3)
                or rotation.shape!=(3,3) or not np.isfinite(k).all()
                or not np.allclose(rotation.T@rotation,np.eye(3),rtol=0,atol=1e-5)):
            raise ValueError("frame")
        self.snapshot = snapshot
        self.transform = rotation @ np.linalg.inv(k)
        self.bits = bytearray(len(FRAMES)*CELLS//8)
        self.memory = SpatialMemoryV4(surfaces=capacity)
        self.hot = {}
        for slot in range(len(FRAMES)*CELLS):
            z = reader(snapshot, slot)
            if z is None or not isfinite(z) or z < 0:
                raise ValueError("invalid capture")
            if z == 0:
                continue
            self.bits[slot//8] |= 1 << (slot%8)
            cue = self._point(slot,z,'live')
            cue.insert(self.memory,snapshot)
            self.hot[slot] = cue
            if len(self.hot)>capacity:
                del self.hot[next(iter(self.hot))]

    def _point(self, slot, z, status):
        y,x = divmod(slot%CELLS,52)
        u,h,v = self.transform @ np.array([12*x+6,12*y+6,1.])*z
        return Cue(slot,(float(u),float(-v),float(h)),status)

    def recall(self, snapshot, slots, reader, movement):
        if snapshot != self.snapshot or not isinstance(movement, Movement):
            raise ValueError("wrong snapshot")
        found, absent = [], []
        for slot in sorted(set(slots)):
            if type(slot) is not int or not 0 <= slot < len(FRAMES)*CELLS:
                raise ValueError("bad slot")
            if slot in self.hot:
                found.append(self.hot[slot])
            elif reader is None or not self.bits[slot//8] & (1 << (slot%8)):
                absent.append(slot)
            else:
                z = reader(snapshot, slot)
                if z is None:
                    absent.append(slot)
                elif not isfinite(z) or z <= 0:
                    raise ValueError("invalid archived measurement")
                else:
                    found.append(self._point(slot,z,'indexed'))
        overlay = SpatialMemoryV4(surfaces=max(1,len(found)))
        for cue in found:
            cue.insert(overlay,snapshot)
        state = overlay.query(snapshot,movement,decision_s=2.)
        if (state.proof.state!='UNKNOWN' or any(v.guaranteed for v in state.supports)
                or {int(v.key) for v in state.supports}!={c.slot for c in found}):
            raise ValueError("cue promoted or dropped")
        return tuple(found),tuple(absent)


def project(cues, motion, t, origin, pose, k):
    """Return native image columns by capsule clearance. Old points only guide sensing."""
    if type(t) is not int or not 1<=t<=17:
        raise ValueError("clock")
    if not cues:
        return []
    xyz = np.asarray([c.xyz for c in cues])
    along = xyz[:,:2] @ motion
    norm = float(motion @ motion)
    when = np.clip(along/norm,t/24,1.) if norm else np.zeros(len(cues))
    gap = np.sum((xyz[:,:2]-when[:,None]*motion)**2,axis=1)
    gap += np.maximum(0.,abs(xyz[:,2])-.30)**2
    world = xyz[:,[0,2,1]]*[1.,1.,-1.]+origin
    cam = np.linalg.solve(pose[:3,:3],(world-pose[:3,3]).T)
    image = (k@cam).T
    out = []
    for j in sorted(range(len(cues)),key=lambda i:(gap[i],-cues[i].tick,cues[i].slot)):
        if image[j,2]<=0:
            continue
        x,y = np.rint(image[j,:2]/image[j,2])
        if 0<=x<624 and 0<=y<360:
            out.append((cues[j].slot,int(x)))
    return out


def purchase(core, proposals, repeat, *, continuous=None):
    """Under fixed cost keep first distinct proposals. Expansion pays for all extra rays."""
    cols = list(core)
    if (len(core) not in (0,32) or len(set(core))!=len(core)
            or any(type(x) is not int or not 0<=x<624 for x in cols)):
        raise ValueError("bad core")
    if repeat is not None:
        if type(repeat) is not int or not 0<=repeat<624:
            raise ValueError("bad revisit")
        if repeat not in cols:
            cols.append(repeat)
    width = len(core)+8
    if continuous is not None:
        for x in continuous:
            if x not in cols and len(cols)<width:
                cols.append(x)
        if len(cols)!=width:
            raise ValueError("incomplete baseline")
    for _,x in proposals:
        if type(x) is not int or not 0<=x<624:
            raise ValueError("invalid projection")
        if x not in cols and (continuous is not None or len(cols)<width):
            cols.append(x)
    grid = np.arange(624)
    while len(cols)<width:
        cols.append(int(np.min(abs(grid[:,None]-cols),axis=1).argmax()) if cols else 0)
    return cols

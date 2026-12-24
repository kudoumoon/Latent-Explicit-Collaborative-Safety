"""Deterministic 2x2 DiT token windows in the 30x52 VAE plane."""
import torch


def index(slot, pos):
    y, x = (int(v)*2 for v in pos)
    if not (0 <= y <= 26 and 0 <= x <= 48 and slot >= 1):
        raise ValueError('window')
    return (slice(None),slice(None),slot,slice(y,y+4),slice(x,x+4))


def norm(a, b):
    return (a.double()-b.double()).norm().item()


def select(pair, loc):
    a, b = pair
    t = loc['slot']
    if a.shape != b.shape or t >= a.shape[2]-4 or a.shape[-2:] != (30,52):
        raise ValueError('past slot')
    dst = index(t, loc['target'])
    target = norm(a[dst],b[dst])
    info = dict(slot=t, target=loc['target'], energy=target, status=loc['status'])
    if loc['status'] == 'ready':
        def diff(pos):
            window = index(t,pos)
            return abs(norm(a[window],b[window])-target)
        off = min(loc['controls'],key=diff)
        info.update(off=off, background=loc['background'])
    elif loc['status'] != 'no_off':
        raise ValueError('no target')
    return info


def replace(a, b, choice, kind):
    native = a.clone()
    key = {'self':'target','target':'target','off':'off','background':'background',
           'transport':'off'}[kind]
    idx = index(choice['slot'],choice[key])
    if kind == 'transport':
        src = index(choice['slot'],choice['target'])
        native[idx] = (a[idx].double() + (b[src].double()-a[src].double())).to(a.dtype)
    elif kind != 'self':
        native[idx] = b[idx]
    return native, norm(native[idx],a[idx])

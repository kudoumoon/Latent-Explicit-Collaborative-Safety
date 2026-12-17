"""Time partition within one HY 4-latent write."""
CELLS = {'O': ('O', 'O'), 'W': ('W', 'W'), 'K': ('W', 'O'),
         'Z': ('Z', 'Z'), 'B': ('Z', 'O')}
BLOCK = 30*52
CUT = 3*BLOCK
SPANS = (slice(0, CUT), slice(CUT, 4*BLOCK))


def combine(dest, first, last, spans=SPANS):
    if dest.shape != first.shape or dest.shape != last.shape or dest.shape[2] != spans[1].stop:
        raise ValueError('time extent')
    for s, src in zip(spans, (first, last), strict=True):
        dest[:, :, s] = src[:, :, s]
    return dest

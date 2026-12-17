"""Stationary synthetic fabric, metric surface observations and native token areas."""
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from experiments.E4_02_history.analyze import check
from .scene import position, view
from experiments.E2_13_delayed.run import fingerprint

SIDES = ('plus', 'minus')


def field(seed, name, phase):
    """Matched rolls share process parameters, not phases or a tile identifier."""
    i = ('A', 'B').index(name)
    rng = np.random.default_rng([414, seed, i])
    angle, pitch, aspect, mix = rng.uniform([0., 14., 1.3, .25], [np.pi, 30., 3., .75])
    noise = np.random.default_rng([seed, 414, phase, i])
    frequency = np.fft.fftfreq(256, d=.003125)
    y, x = frequency[:, None], frequency[None]
    u = x*np.cos(angle)+y*np.sin(angle)
    v = y*np.cos(angle)-x*np.sin(angle)

    def band(a, b, f):
        density = np.exp(-.5*(((abs(a)-f)/(.40*f))**2+(aspect*b/f)**2))
        z = np.fft.ifft2(np.fft.fft2(noise.normal(size=(256, 256)))*density).real
        return (z-z.mean())/z.std()

    return np.tanh(.8*(mix*band(u, v, pitch)+(1-mix)*band(v, u, pitch*1.15)))


def surface(frame, far):
    """Measurement only. No segmentation buffer, hidden cart sizes or identity."""
    d, k = frame['depth'], frame['K']
    eye = frame['camera_to_world'][0, 3]
    dx = far-eye-d
    y = (k[0, 2]-np.arange(832))[None, :]*d/k[0, 0]
    z = 1+(k[1, 2]-np.arange(480))[:, None]*d/k[1, 1]
    ans = []
    for sign in (1, -1):
        lane = (sign*y >= .68) & (sign*y <= .86)
        keep = lane & frame['valid'] & (z > .80) & (z < 1.30) & (dx > .010001) & (dx < .549999)
        check(keep.any(), 'no measured side')
        r, c = np.where(keep)
        check(np.ptp(y[keep]) < 1e-8, 'multiple surfaces')
        ans.append((r, c, dx[keep]-.01, z[keep]-.80))
    return ans


def areas(masks):
    return masks.reshape(2, 30, 16, 52, 16).mean((2, 4))


def vision_areas(masks):
    """Area overlap, not the network's bicubic receptive field."""
    def matrix(n):
        lo = np.arange(27)[:, None]*14*n/384
        size = 14*n/384
        pix = np.arange(n)[None, :]
        return np.maximum(0., np.minimum(lo+size, pix+1)-np.maximum(lo, pix))/size
    return matrix(480) @ masks.astype(float) @ matrix(832).T


def geometry(meta, phase, archive=None):
    hashes = []
    samples = []
    for j in range(13):
        t = 22*phase+j/12
        _, far = position(t)
        frame = view(meta, t)
        hashes.append(fingerprint(frame))
        if archive is not None:
            with (archive/f"depth_{meta['seed']}_{phase}_{meta['world'][0]}_{j}.npz").open("xb") as handle:
                np.savez_compressed(handle, **frame)
        sides = surface(frame, far)
        samples.append((frame['rgb'], sides))
    return samples, hashes


def observe_clip(seed, phase, samples, names):
    # The web advances under full occlusion. Each side exposes a fresh piece.
    # Identical controls have exactly replicated material and surface lighting.
    textures = [field(seed, name, phase) for name in names] if names else None
    light = np.random.default_rng([414, seed, phase, 97])
    level, slope = light.uniform([.76, -.22], [1.18, .22])
    frames, coverage = [], []
    for j, (base, sides) in enumerate(samples):
        rgb = base.copy()
        masks = np.zeros((2, 480, 832), dtype=bool)
        for i, (r, c, x, z) in enumerate(sides):
            masks[i, r, c] = True
            if textures is not None:
                # Bilinear sampling of the continuous surface at measured hits.
                u, v = x/.003125, z/.003125
                a, b = u.astype(int), v.astype(int)
                p, q = u-a, v-b
                tex = textures[i]
                val = ((1-q)*((1-p)*tex[b, a]+p*tex[b, a+1])
                       + q*((1-p)*tex[b+1, a]+p*tex[b+1, a+1]))
                luminance = (126+88*val)*(level+slope*(z-.25))
                rgb[r, c] = np.rint(luminance.clip(0, 255)).astype(np.uint8)[:, None]
        frames.append(rgb)
        coverage.append(masks.sum((1, 2)).tolist())
        if j == 0:
            vit = vision_areas(masks)
            check((vit.sum((1, 2)) > 0).all(), 'no vision area')
        if j == 12:
            grid = areas(masks)
            check((grid.sum((1, 2)) > 0).all(), 'no latent area')
    eyes = np.array([position(22*phase+j/3)[0] for j in range(4)])
    clip = dict(rgb=np.stack(frames), weights=grid, vision_weights=vit, eye=eyes-eyes[0])
    return clip, coverage


def rectify(clip, samples):
    """Full common side surface in local coordinates, 36 by 32 equal-area cells.

    Inverse projection uses measured plane coordinates, no identity input.
    """
    rows = []
    for frame, (_, sides) in zip(clip['rgb'], samples, strict=True):
        pair = []
        for r, c, x, z in sides:
            # Side plane is frontal in (1/depth, height/depth) coordinates.
            # Fit a homography from metric plane to image using its four outer samples.
            indices = []
            for u, v in ((0., 0.), (.54, 0.), (0., .50), (.54, .50)):
                indices.append(np.argmin((x-u)**2+(z-v)**2))
            a = np.stack((x, z), 1)[indices].astype(np.float32)
            b = np.stack((c, r), 1)[indices].astype(np.float32)
            h = cv2.getPerspectiveTransform(a, b)
            xx, zz = np.meshgrid(np.linspace(.02, .52, 36), np.linspace(.02, .48, 32))
            uv = np.stack((xx, zz, np.ones_like(xx)), -1) @ h.T
            uv = uv[..., :2]/uv[..., 2:]
            base = frame[..., 0].astype(float)
            check(np.isfinite(uv).all() and (uv >= 0).all() and (uv < [831, 479]).all(), 'projection')
            p, q = uv[..., 0], uv[..., 1]
            i, j = p.astype(int), q.astype(int)
            p, q = p-i, q-j
            pair.append((1-q)*((1-p)*base[j, i]+p*base[j, i+1])
                        + q*((1-p)*base[j+1, i]+p*base[j+1, i+1]))
        rows.append(pair)
    return np.array(rows)


def store_clip(folder, clip):
    key = sha256(clip['rgb'].tobytes()).hexdigest()
    path = Path(folder)/f'{key}.npz'
    with path.open('xb') as f:
        np.savez_compressed(f, **clip)
    with np.load(path, allow_pickle=False) as archive:
        check(set(archive.files) == set(clip) and
              all(np.array_equal(archive[k], v) for k, v in clip.items()), 'round trip')
    return key, sha256(path.read_bytes()).hexdigest()

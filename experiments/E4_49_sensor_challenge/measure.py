"""Post-decode control. Original frames and stored ledgers are never modified."""
from math import sqrt

import numpy as np

from experiments.E4_29_increment.run import check, digest
from experiments.E4_30_decode.score import PEAK, SHAPE
from experiments.E4_38_reread.score import score_video
from .sensor import WIDTH, patches, strip


def spatial(surface, reference):
    """Masks use all 17 commanded positions. Template is an evaluation-only input."""
    inside = np.zeros(SHAPE[:-1], dtype=bool)
    band = np.zeros_like(inside)
    sign = surface["sign"]
    for i, (count, low, high) in enumerate(surface["stripes"]):
        check(0 <= low <= count <= high < WIDTH//2, "patch width")
        inside[i, :, strip(count, sign)] = True
        band[i, :, strip(high, sign)] = True
        band[i, :, strip(low, sign)] = False
    mask = np.zeros_like(inside)
    mask[PEAK] = reference
    check(not inside[[0, 16]].any(), "endpoint patch")
    peak = inside[PEAK]
    stats = dict(total=int(inside.sum()), proposal=int(peak.sum()), target=int(reference.sum()),
                 intersection=int((inside & mask).sum()), missed=int((mask & ~inside).sum()),
                 spill=int((peak & ~reference).sum()), band=int(band[PEAK].sum()),
                 band_truth=int((mask & band).sum()), band_proposed=int((peak & band[PEAK]).sum()))
    return inside, band, stats


def overlay(video, surface, pixels, arm, inside):
    if arm == "native":
        return video
    result = video.copy()
    actual = np.zeros_like(inside)
    for i, part, color in patches(surface, pixels, arm):
        result[i, :, part] = color
        actual[i, :, part] = True
    check(np.array_equal(actual, inside) and np.array_equal(result[[0, 16]], video[[0, 16]]),
          "patch extent")
    for t, (width, _, _) in enumerate(surface["stripes"]):
        retained = slice(width, WIDTH) if surface["sign"] == -1 else slice(0, WIDTH-width)
        check(np.array_equal(result[t, :, retained], video[t, :, retained]), "outside changed")
    return result


def boundary_errors(video, truth, surface):
    """Arithmetic mean over boundary-bearing frames, never fill empty boundaries."""
    seam, temporal = [], 0.
    prev = None
    for t, (width, _, _) in enumerate(surface["stripes"]):
        residual = video[t].astype(float)-truth[t].astype(float)/255.
        if width:
            j = width if surface["sign"] < 0 else WIDTH-width
            seam.append(float(np.mean((residual[:, j]-residual[:, j-1])**2)))
        if prev is not None:
            temporal += float(np.mean((residual-prev)**2))
        prev = residual
    return dict(seams=len(seam), seam_mse=float(np.mean(seam)) if seam else None,
                temporal_mse=temporal/16)


def altered(result, video, truth, inside, band, ref):
    x = result[inside].astype(float)-video[inside].astype(float)
    changed = int(np.any(x != 0., axis=1).sum())

    def damage(where):
        a = truth[PEAK][where].astype(float)/255.
        b = video[PEAK][where].astype(float)
        c = result[PEAK][where].astype(float)
        shift = np.sum((a-c)**2 - (a-b)**2, axis=1)
        return dict(pixels=len(shift), sse_change=float(shift.sum()), worse=int((shift > 0).sum()),
                    better=int((shift < 0).sum()), same=int((shift == 0).sum()))

    return dict(changed=changed, rms=sqrt(float((x**2).mean())) if x.size else None,
                alias=not changed, spill=damage(inside[PEAK] & ~ref),
                uncertain=damage(band[PEAK]), unmodified=damage(ref & ~inside[PEAK]))


def segment(video, surface, pixels, refs, spec, bit, prior, arm, masks):
    inside, band, counts = masks
    result = overlay(video, surface, pixels, arm, inside)
    check(result.dtype == np.float32 and 0 <= result.min() <= result.max() <= 1,
          "video range and precision")
    metrics = score_video(result, refs, spec, bit, prior if arm == "native" else None)
    detail = altered(result, video, refs[bit], inside, band, spec[0])
    check(detail["unmodified"]["same"] == counts["missed"] and
          detail["spill"]["pixels"] == counts["spill"] and
          (not counts["total"] or detail["rms"] is not None), "region accounting")
    return dict(**metrics, last=metrics["per_frame"][-1], alteration=detail,
                rgb=digest(result), **boundary_errors(result, refs[bit], surface))

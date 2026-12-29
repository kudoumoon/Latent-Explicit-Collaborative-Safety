"""Evaluation-only functions for the second, complete 17-frame excursion."""
import numpy as np

from experiments.E4_29_increment.run import bits, check, digest
from experiments.E4_30_decode.score import PEAK, credit
from experiments.E4_38_reread.score import score_video
from scripts.write_jobs import FIELDS


def replay(first):
    # The reference to be copied is the previous generation, never sensor RGB.
    out = first.copy()
    out[0] = first[-1]
    return out


def symmetric(x):
    check(x.shape[0] == 17 and x.dtype == np.float32, "expected a full FP32 excursion")
    result = x.copy()
    for j in range(1, 8):
        frame = ((x[j].astype(float)+x[16-j].astype(float))/2).astype(np.float32)
        result[j] = result[16-j] = frame
    return result


def temporal(x, truth):
    """Mean squared error of successive differences and mean squared change."""
    check(x.shape == truth.shape and len(x) == 17, "time axis")
    before = x[0].astype(float)
    target = truth[0].astype(float)/255
    error, energy = [], []
    for i in range(1, 17):
        after = x[i].astype(float)
        label = truth[i].astype(float)/255
        delta = after-before
        energy.append(float(np.mean(delta**2)))
        error.append(float(np.mean((delta-(label-target))**2)))
        before, target = after, label
    return float(np.mean(error)), float(np.mean(energy))


def centered(x, truth, mask):
    """Each masked frame has its own channel means. Denominator counts RGB entries."""
    total, count = 0., 0
    for y, ref, region in zip(x[PEAK], truth[PEAK], mask, strict=True):
        residual = y[region].astype(float)-ref[region].astype(float)/255
        check(len(residual) > 0, "missing local frame")
        total += float(np.sum((residual-residual.mean(0))**2))
        count += residual.size
    return total/count


def measure(k, x, refs, spec):
    bit = bits(k[1], k[2])
    mask, a, b = spec
    previous = score_video(x, refs, spec, bit)
    temporal_mse, energy = temporal(x, refs[bit])
    midpoint = float(np.mean((x[PEAK][mask].astype(float)-(a+b)/2)**2))
    gap = float(np.mean((a-b)**2))
    check(gap > 0, "indistinguishable templates")
    return dict(zip(FIELDS, k, strict=True)) | previous | dict(
        last=previous["per_frame"][-1], rgb=digest(x), temporal_mse=temporal_mse,
        energy=energy, centered_mse=centered(x, refs[bit], mask), mid_mse=midpoint, gap=gap)


def difference(a, b):
    """Per-channel MSE across two first-excursion seeds, with streaming FP64 arithmetic."""
    check(a.shape == b.shape and len(a) > 0, "paired noise shape")
    return float(np.mean([np.mean((x.astype(float)-y.astype(float))**2)
                          for x, y in zip(a, b, strict=True)]))


def matched(off, on, change):
    check(off["gap"] == on["gap"] > 0 and change in ("same", "opposite"),
          "matched templates")
    r = on["p"]-off["p"]
    pair = dict(change=change, off=off["world"], on=on["world"], r=r, rank=credit(r))
    if change == "same":
        check((off["bit"], on["bit"]) == (0, 1), "class order")
        loss = (off["local_mse"]+on["local_mse"])/2
        midpoint = (off["mid_mse"]+on["mid_mse"])/2
        gap = off["gap"]/4
        residue = loss-(midpoint+gap-r/4)
        check(abs(residue) <= 1.e-12, "paired midpoint identity")
        pair.update(local_mse=loss, midpoint=midpoint, quarter_gap=gap, residue=residue)
    else:
        check(off["bit"] == on["bit"], "opposite-side matching")
    return pair

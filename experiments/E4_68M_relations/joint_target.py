"""Joint Brier objective for action pairs at the same measured centre."""
import torch


def objective(bank, weights, label):
    """Return loss, number of supervised bits and number of positive bits, as in M11b.

    For normalized path weights the four-state Brier sum on (a, b) equals
    the two marginal squared errors plus the squared error on their XOR.
    Each of k eligible bits occurs in k-1 unordered pairs. Dividing the
    pair sum by k-1 therefore keeps each M11b marginal exactly once.
    """
    if weights.dtype != torch.float32:
        raise ValueError('FP32 path weights required')
    bits = bank.gap < -.001
    available = bank.available[:, None]
    use = (label >= 0) & (bits & available).any(-1) & (~bits & available).any(-1)
    count = use.sum()
    if count.item() == 0:
        raise ValueError('no supervised disagreements in batch')

    # Preserve the M11b marginal even when only one action has a known disagreement.
    mass = weights.masked_fill(~bank.available, 0.)
    error = (bits*mass[:, None]).sum(-1) - label.float()
    marginal = error[use].square().sum()

    # Slice centres first. The only differentiable gather selects each row once.
    k = use.sum(1)
    paired = k >= 2
    selected = use.transpose(1, 2)[paired]
    wrong = bits.transpose(1, 2)[paired] != (label.transpose(1, 2)[paired] == 1)[..., None]
    a, b = torch.triu_indices(label.shape[1], label.shape[1], offset=1, device=label.device)
    # The predicted XOR is wrong precisely when one path bit is wrong and one right.
    # Sum this mass directly, including tiny probabilities near a correct prediction.
    mismatch = wrong[:, a] ^ wrong[:, b]
    residual = (mismatch*mass[paired][:, None]).sum(-1)
    pair_error = residual.square().masked_fill(~(selected[:, a] & selected[:, b]), 0.)
    extra = (pair_error.sum(-1)/(k[paired]-1)).sum()
    return (marginal + extra)/count, count, (label[use] == 1).sum()

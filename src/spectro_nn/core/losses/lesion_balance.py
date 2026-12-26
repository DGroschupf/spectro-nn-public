"""Per-lesion count balance: the activity around a lesion has to add up.

Why
---
The partial-volume effect moves activity from a lesion into the tissue around
it; it does not create any. A network that recovers a lesion has to take the
counts from the ring. On the coupled test (2544 lesions of 1 ml and more,
ring = 3 voxels) safe fills the lesion (deficit 0.07 of the lesion's reference
counts for >= 10 ml) but leaves the ring at +0.55: summed over lesion and ring
it holds 0.48 reference-lesions of counts too many, 87 % of its ring excess is
created activity. The body-L1 baseline errs the other way (net -0.12).

No existing term sees this. The region L1 terms charge a voxel with
``1 / |region|`` and cannot tell a displaced count from a created one; the
ring terms charge each ring voxel, so lowering the ring next to an edge that
is not known to the voxel lowers the lesion edge with it (``RingOS``: lesion
deficit 0.07 -> 0.26); the crop-normalised transport term sees a lesion
neighbourhood as a few percent of a trunk crop's activity.

What
----
For every lesion ``l`` of a sample take its neighbourhood ``N_l`` -- the lesion
voxels plus the ring voxels nearer to it than to any other lesion
(:func:`~spectro_nn.core.filters.peri_lesion_neighbourhoods`, body only,
kidneys left out) -- and charge the signed sum of the error over it, relative
to the counts the lesion has in the reference::

    b_l = sum_{N_l} (pred - target) / sum_{L_l} target
    loss = mean_l  huber(b_l)        (smooth L1, quadratic below ``beta``)

Properties the tests pin down:

* activity that only moves inside ``N_l`` costs nothing: a lesion edge one
  voxel too far out or in is free, as is any split of the counts between the
  lesion and its ring;
* activity created or deleted in ``N_l`` costs its size in lesions: ``f`` of
  the lesion's reference counts costs ``f``, wherever in ``N_l`` it sits and
  whichever sign it has;
* errors outside ``N_l`` are invisible to this term (the body terms own them);
* scale-free per lesion, and every lesion of the batch weighs the same, as in
  the lesion-level averages the evaluation reports;
* the gradient is the same in every voxel of ``N_l`` (it says "less" or "more"
  without saying where), so the other terms decide where the counts go.

It does not place an edge; it asks that the counts the network moves into a
lesion are the ones it removes from the ring. Lesions smaller than 1 ml (16
voxels of 4 mm), cut by a crop border to less than that, or without
reference counts, are left out. The reduction runs in float32 with autocast
off: the sums pool up to tens of thousands of voxels.
"""

import torch
from torch import Tensor
from torch.nn import functional

from spectro_nn.core.filters import PERI_LESION_RING_STEPS, peri_lesion_neighbourhoods
from spectro_nn.core.labels import LESION_MIN_LABEL

#: A lesion needs this many voxels in the crop (1 ml at 0.064 ml per voxel, the
#: size the evaluation scores lesions from).
LESION_BALANCE_MIN_VOXELS = 16
#: Relative imbalance below which the penalty turns quadratic, so the term
#: does not chatter around a balanced neighbourhood.
LESION_BALANCE_BETA = 0.05
_MIN_MASS = 1e-6


def lesion_balance_loss(
    pred: Tensor,
    target: Tensor,
    lesion_map: Tensor,
    body: Tensor,
    steps: int = PERI_LESION_RING_STEPS,
    min_voxels: int = LESION_BALANCE_MIN_VOXELS,
    beta: float = LESION_BALANCE_BETA,
) -> Tensor:
    """Mean over the lesions of the batch of the relative count imbalance.

    Args:
        pred: Prediction (B, 1, D, H, W), normalised activity.
        target: Reference with the same shape.
        lesion_map: Lesion label map with the same shape; labels ``>= 3`` are
            lesions, 1 and 2 kidneys.
        body: Body mask with the same shape, > 0 inside.
        steps: Ring width in 6-connected dilation steps.
        min_voxels: Fewest body voxels a lesion needs in the crop.
        beta: Relative imbalance up to which the penalty is quadratic;
            ``0`` is the plain absolute value.

    Returns:
        Scalar; 0 when no lesion qualifies.

    Raises:
        ValueError: If the volumes disagree in shape or have several channels,
            or ``beta`` is negative.
    """
    if (
        pred.shape != target.shape
        or pred.shape != lesion_map.shape
        or pred.shape != body.shape
    ):
        msg = (
            "pred, target, lesion_map and body must share one shape, got "
            f"{tuple(pred.shape)}, {tuple(target.shape)}, "
            f"{tuple(lesion_map.shape)}, {tuple(body.shape)}"
        )
        raise ValueError(msg)
    if pred.ndim != 5 or pred.shape[1] != 1:
        msg = f"expected (B, 1, D, H, W), got {tuple(pred.shape)}"
        raise ValueError(msg)
    if beta < 0:
        msg = f"beta must be >= 0, got {beta}"
        raise ValueError(msg)

    with torch.autocast(device_type=pred.device.type, enabled=False):
        labels = lesion_map.float()
        region = peri_lesion_neighbourhoods(labels, body, steps)
        member = region > 0
        if not bool(member.any()):
            return pred.new_tensor(0.0)

        batch = pred.shape[0]
        n_labels = int(region.max().item()) + 1
        sample = torch.arange(batch, device=pred.device).view(batch, 1, 1, 1, 1)
        bins = (sample * n_labels).expand_as(region)[member] + region[member].long()
        n_bins = batch * n_labels

        error = (pred.float() - target.float())[member]
        reference = target.float()[member]
        in_lesion = (labels[member] >= LESION_MIN_LABEL).float()

        zeros = pred.new_zeros(n_bins, dtype=torch.float32)
        balance = zeros.index_add(0, bins, error)
        mass = zeros.index_add(0, bins, reference * in_lesion)
        voxels = zeros.index_add(0, bins, in_lesion)

        valid = (voxels >= min_voxels) & (mass > _MIN_MASS)
        if not bool(valid.any()):
            return pred.new_tensor(0.0)
        relative = balance[valid] / mass[valid]
        return functional.smooth_l1_loss(
            relative, torch.zeros_like(relative), beta=beta
        )

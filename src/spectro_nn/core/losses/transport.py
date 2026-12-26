"""Multi-scale transport loss: how far activity has to move to become the target.

The partial-volume effect does not destroy activity, it moves it: a lesion's
counts land in the tissue around it, within the resolution of the camera. A
voxel-wise loss cannot see that. It charges a lesion placed one voxel off as
activity missing in one place and invented in another, and it charges activity
that is deleted or created no more than a short misplacement. Under an
uncertain lesion edge the voxel-wise L1 optimum is the median, which deletes a
small lesion; region-weighted terms can buy lesion recovery with activity the
surrounding ring keeps.

The earth mover's (Wasserstein-1) distance charges moved activity times the
distance it moves, and activity that has to be created or deleted at the
highest price. Exactly it is a flow problem — the least total flux that turns
one map into the other — too costly to solve per training step in 3D. This
module uses the multi-scale approximation (Indyk & Thaper 2003, Shirdhonkar &
Jacobs 2008). For the signed difference ``d = (pred - target) * mask``::

    cost = sum|d| + sum_s s * sum|G_s * d| + total_weight * |sum d|

with ``G_s`` a Gaussian of ``s`` voxels. A displacement by ``delta`` leaves a
positive and a negative lobe ``delta`` apart. A blur wider than ``delta``
overlaps and cancels them, so the displacement is charged on the scales up to
about ``delta`` only: the further activity moves, the more scales charge it,
and with the larger weights. Created or deleted activity cancels on no scale.
The last term charges the net activity of the patch, the coarsest scale.

Each sample is normalised by ``(1 + sum s + total_weight) * sum(target * mask)``:

* a uniform level error of a fraction ``f`` costs exactly ``f``, and any error
  of one sign (pure creation or pure deletion) costs exactly its NMAE;
* an error that only relocates activity costs less than its NMAE, the less the
  shorter the distance;
* scaling prediction and target together changes nothing, so a 168 h sample
  with a tenth of the 24 h activity weighs as much as a 24 h sample.

The blur pads with zeros, so it never adds mass and the cost never exceeds the
NMAE. A difference within about ``3 * s`` voxels of the patch border partly
leaves the patch at scale ``s`` and is charged a little less there.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from spectro_nn.core.filters import gaussian_blur3d

#: Gaussian scales in voxels: 4, 8, 16 and 32 mm on the 4 mm grid, from below
#: the lesion size to beyond the 20-24 mm FWHM of 177Lu SPECT.
TRANSPORT_SIGMAS: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0)
#: Weight of the patch's net activity error, twice the largest scale: creating
#: or deleting activity costs more than moving it across every scale.
TRANSPORT_TOTAL_WEIGHT = 16.0
#: Kernel radius in sigmas; 3 keeps 99.7 % of each axis' Gaussian.
_TRUNCATE = 3.0
#: Samples whose target holds less activity than this inside the mask have no
#: reference to normalise by and are left out.
_MIN_MASS = 1e-6


def transport_loss(
    pred: Tensor,
    target: Tensor,
    mask: Tensor,
    sigmas: Sequence[float] = TRANSPORT_SIGMAS,
    total_weight: float = TRANSPORT_TOTAL_WEIGHT,
) -> Tensor:
    """Multi-scale earth mover's distance between ``pred`` and ``target``.

    Args:
        pred: Predicted activity (B, C, D, H, W).
        target: Reference activity (B, C, D, H, W).
        mask: Region the activity is compared in, e.g. the body mask, as
            (B, 1, D, H, W) or (B, C, D, H, W). Values outside it are ignored.
        sigmas: Gaussian scales in voxels; each is weighted by its own size.
        total_weight: Weight of the net activity error of the sample.

    Returns:
        Scalar mean over the samples whose target holds activity inside the
        mask; 0 when none does. Computed in float32 with autocast off: the
        cost sums millions of signed differences.

    Raises:
        ValueError: A scale or the total weight is negative.
    """
    if any(sigma <= 0 for sigma in sigmas) or total_weight < 0:
        msg = (
            "transport scales must be > 0 and total_weight >= 0, "
            f"got {sigmas}, {total_weight}"
        )
        raise ValueError(msg)
    with torch.autocast(device_type=pred.device.type, enabled=False):
        region = mask.float()
        diff = (pred.float() - target.float()) * region
        dims = tuple(range(1, diff.ndim))
        cost = diff.abs().sum(dim=dims)
        for sigma in sigmas:
            blurred = gaussian_blur3d(
                diff, sigma=sigma, truncate=_TRUNCATE, padding="zeros"
            )
            cost = cost + sigma * blurred.abs().sum(dim=dims)
        cost = cost + total_weight * diff.sum(dim=dims).abs()
        mass = (target.float() * region).sum(dim=dims)
        valid = (mass > _MIN_MASS).float()
        scale = 1.0 + float(sum(sigmas)) + total_weight
        per_sample = cost / (scale * mass.clamp_min(_MIN_MASS))
        return (per_sample * valid).sum() / valid.sum().clamp_min(1.0)

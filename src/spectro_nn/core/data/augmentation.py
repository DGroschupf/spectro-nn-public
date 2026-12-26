"""Plan-3 Alternating-Noise augmentation policy for 3D volumetric tensors.

The coin-flip strategy alternates between Gaussian and Poisson noise on a
per-call or per-sample basis. Gaussian noise models electronic detector noise;
Poisson noise models photon-counting acquisition statistics, which are the
dominant noise source in SPECT/PET imaging.
"""

import torch
from torch import Tensor


def apply_alternating_noise(
    x: Tensor,
    p_gaussian: float = 0.5,
    gaussian_std: float = 0.01,
    poisson_scale: float = 100.0,
) -> Tensor:
    """Apply Gaussian or Poisson noise based on a Bernoulli coin flip.

    With probability ``p_gaussian`` Gaussian noise is added; otherwise
    Poisson noise is simulated by scaling the input to integer counts,
    sampling from a Poisson distribution, and rescaling back.

    Args:
        x:              Input tensor of any shape. Values must be >= 0 for the
                        Poisson branch; activity maps satisfy this naturally.
        p_gaussian:     Probability of choosing Gaussian noise.
        gaussian_std:   Standard deviation of the additive Gaussian noise.
        poisson_scale:  Converts activity values to approximate integer count
                        space before Poisson sampling.

    Returns:
        Augmented tensor with the same shape and device as ``x``.
    """
    if torch.rand(1, device=x.device).item() < p_gaussian:
        return x + torch.randn_like(x) * gaussian_std
    # Poisson branch: scale to count space, sample, rescale
    counts = (x * poisson_scale).clamp(min=0.0)
    return torch.poisson(counts) / poisson_scale


def apply_alternating_noise_batch(
    batch: Tensor,
    p_gaussian: float = 0.5,
    gaussian_std: float = 0.01,
    poisson_scale: float = 100.0,
) -> Tensor:
    """Apply the coin-flip noise policy independently to each sample in a batch.

    Args:
        batch:          Input tensor of shape (B, C, D, H, W).
        p_gaussian:     Per-sample probability of Gaussian noise.
        gaussian_std:   Standard deviation for the Gaussian branch.
        poisson_scale:  Count-space scale factor for the Poisson branch.

    Returns:
        Augmented batch tensor of shape (B, C, D, H, W).
    """
    result = torch.empty_like(batch)
    for index in range(batch.shape[0]):
        result[index] = apply_alternating_noise(
            batch[index],
            p_gaussian=p_gaussian,
            gaussian_std=gaussian_std,
            poisson_scale=poisson_scale,
        )
    return result

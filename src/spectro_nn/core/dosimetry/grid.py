"""The SPECT voxel grid — shared by ROI geometry and by dose rescaling.

Kept separate from ``rois`` and ``curves`` because both need it: ROI volumes
are voxel counts times ``VOXEL_VOLUME_ML``, and ``roi_mass_g`` turns that same
volume into a mass. A shared leaf module keeps the two importable in either
order.
"""

from __future__ import annotations

# SPECT grid spacing in mm, in array-axis order (axial, in-plane, in-plane).
# Isotropic: the spectro co-registration pipeline (configs/workflows/
# full_pipeline_auto.yaml -> co_registration_default.yaml) resamples every
# patient onto target_isotropic_spacing_mm, currently 4.0 mm. Overridable per
# run via ``--voxel-size-mm`` (CLI) / ``voxel_size_mm`` (this module's
# functions) if that config value ever changes.
VOXEL_SPACING_MM: tuple[float, float, float] = (4.0, 4.0, 4.0)

VOXEL_VOLUME_ML = (
    VOXEL_SPACING_MM[0] * VOXEL_SPACING_MM[1] * VOXEL_SPACING_MM[2] / 1000.0
)

TISSUE_DENSITY_G_ML = 1.04  # g/mL

_VOLUME_NDIM = 3

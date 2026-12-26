"""Label conventions shared by losses, metrics, transforms and the evaluator.

Two integer label spaces meet in this project and used to be re-declared in
every module that touched them:

* the **TotalSegmentator** ``segmentation`` volume, where the kidneys are 2/3
  and the skeleton spans several label ranges, and
* the project's own multi-label ``lesion_map`` (``utils/lesion_map``): 0 =
  background, 1 = left kidney, 2 = right kidney, and every label >= 3 is one
  individual lesion.

Everything that slices either volume by label imports the constants from here,
so a convention change is one edit.
"""

from __future__ import annotations

# --- TotalSegmentator ``segmentation`` -------------------------------------
TOTALSEG_KIDNEY_LABELS: tuple[int, ...] = (2, 3)  # kidney_right, kidney_left
TOTALSEG_BONE_LABELS: tuple[int, ...] = (
    *range(25, 51),  # sacrum (25) + all vertebrae (26-50)
    *range(69, 79),  # humerus, scapula, clavicula, femur, hip
    91,  # skull
    *range(92, 116),  # ribs (92-115)
    116,  # sternum
    117,  # costal cartilages
)
TOTALSEG_KIDNEY_CYST_LABELS: tuple[int, ...] = (23, 24)  # left, right
# Structures besides the kidneys that aimed crops target and the PVC boundary
# term measures.
TOTALSEG_NON_KIDNEY_TARGET_LABELS: tuple[int, ...] = (
    *TOTALSEG_KIDNEY_CYST_LABELS,
    *TOTALSEG_BONE_LABELS,
)

# --- project ``lesion_map`` -------------------------------------------------
LESION_MAP_KIDNEY_LABELS: tuple[int, int] = (1, 2)  # left, right
LESION_MIN_LABEL: int = 3  # every label >= this is one lesion

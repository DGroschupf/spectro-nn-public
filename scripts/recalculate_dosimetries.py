#!/usr/bin/env python3
"""Recompute dosimetries saved in the frontend at a given isotropic voxel size.

The default, 4 mm, is the current spectro co-registration grid; each saved
dosimetry JSON is overwritten in place.

Existing saved dosimetry JSONs (e.g. computed before the VOXEL_SPACING_MM fix)
carry stale per-ROI volume/activity/dose numbers. This script re-runs
compute_dosimetry() over the same source .npz folder with the correct voxel
size and writes the result back to the original JSON path.
"""

import argparse
import json
import sys
from pathlib import Path

# Make src/ importable (spectro_nn, spectro_ui) when run without an install.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from spectro_nn.cli._dosimetry import compute_dosimetry  # noqa: E402
from spectro_ui.services import prefs_service  # noqa: E402


def resolve_npz_folder(payload: dict, json_path: Path) -> Path | None:
    """Best-effort path to the folder that holds the timepoint NPZs."""
    src = payload.get("source_folder")
    if src:
        candidate = Path(src).expanduser()
        if candidate.is_dir():
            return candidate
    parent = json_path.parent
    if any(parent.glob("*.npz")):
        return parent
    return None


def _load_payload(label: str, dos: dict) -> tuple[Path, dict] | None:
    """Read one saved dosimetry's JSON, or explain why it is skipped."""
    json_path_str = dos.get("json_path")
    if not json_path_str:
        print(f"Skipping '{label}': no JSON path")
        return None

    json_path = Path(json_path_str).expanduser()
    if not json_path.is_file():
        print(f"Skipping '{label}': JSON file not found at {json_path}")
        return None

    try:
        return json_path, json.loads(json_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        print(f"Skipping '{label}': could not read JSON ({exc})")
        return None


def _recompute(
    label: str, npz_folder: Path, payload: dict, voxel_size_mm: float
) -> dict | None:
    """Recompute one dosimetry, retrying without the lesion-map requirement.

    Real patient data carries no lesion annotations, so a "no lesion map"
    failure is expected there and is not a reason to skip the record.
    """
    kwargs = {
        "true_source": payload.get("true_source", "auto"),
        "with_dose": bool(payload.get("dose_enabled", False)),
        "voxel_size_mm": voxel_size_mm,
    }
    try:
        return compute_dosimetry(npz_folder, require_lesion_map=True, **kwargs)
    except FileNotFoundError as exc:
        print(f"Skipping '{label}': {exc}")
        return None
    except ValueError as exc:
        if "no lesion map" not in str(exc):
            print(f"Skipping '{label}': {exc}")
            return None
    try:
        return compute_dosimetry(npz_folder, require_lesion_map=False, **kwargs)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Skipping '{label}': {exc}")
        return None


def _process(dos: dict, voxel_size_mm: float) -> None:
    """Recompute one saved dosimetry in place."""
    label = dos.get("label", "unnamed")
    loaded = _load_payload(label, dos)
    if loaded is None:
        return
    json_path, old_payload = loaded

    npz_folder = resolve_npz_folder(old_payload, json_path)
    if npz_folder is None:
        print(f"Skipping '{label}': could not locate timepoint .npz folder")
        return

    result = _recompute(label, npz_folder, old_payload, voxel_size_mm)
    if result is None:
        return

    run_meta = old_payload.get("run")
    if isinstance(run_meta, dict):
        result["run"] = run_meta

    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"Recomputed '{label}' @ {voxel_size_mm} mm -> {json_path} "
        f"(source: {npz_folder})"
    )


def main() -> None:
    """Recompute every saved dosimetry in place at the given voxel size."""
    parser = argparse.ArgumentParser(
        description="Recompute saved dosimetries in place at a given voxel size."
    )
    parser.add_argument(
        "--voxel-size-mm",
        type=float,
        default=4.0,
        help="Isotropic grid spacing (mm) to recompute with (default: 4.0, "
        "matching co_registration_default.yaml's target_isotropic_spacing_mm).",
    )
    args = parser.parse_args()

    dosimetries = prefs_service.list_saved_dosimetries(None)
    if not dosimetries:
        print("No saved dosimetries found in preferences.")
        return

    print(f"Found {len(dosimetries)} saved dosimetries.")
    for dos in dosimetries:
        _process(dos, args.voxel_size_mm)


if __name__ == "__main__":
    main()

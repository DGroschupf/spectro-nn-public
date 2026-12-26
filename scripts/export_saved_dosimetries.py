#!/usr/bin/env python3
"""Copy dosimetries saved in the frontend into a target directory.

Each dosimetry lands in a subfolder named after its label.
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

# Make src/ importable (spectro_nn, spectro_ui) when run without an install.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from spectro_ui.services import prefs_service  # noqa: E402


def sanitize_filename(name: str) -> str:
    """Sanitize the label to be a valid folder name."""
    name = re.sub(r'[<>:"/\\|?*]', "_", name)
    return name.strip()


def main() -> None:
    """Copy every saved dosimetry into the target folder."""
    parser = argparse.ArgumentParser(
        description="Extract saved dosimetries to a target folder."
    )
    parser.add_argument(
        "target_folder", type=Path, help="Folder to save the dosimetries into."
    )
    parser.add_argument(
        "--no-npz",
        action="store_true",
        help="Skip copying .npz files found alongside the json.",
    )
    args = parser.parse_args()

    target = args.target_folder
    target.mkdir(parents=True, exist_ok=True)

    # list_saved_dosimetries takes a local_root but defaults to reading
    #  ~/.spectro-nn/prefs.json
    # if None is passed (since standard preferences have moved there).
    dosimetries = prefs_service.list_saved_dosimetries(None)

    if not dosimetries:
        print("No saved dosimetries found in preferences.")
        return

    print(f"Found {len(dosimetries)} saved dosimetries.")

    for dos in dosimetries:
        label = dos.get("label", "unnamed")
        json_path_str = dos.get("json_path")

        if not json_path_str:
            print(f"Skipping '{label}': no JSON path")
            continue

        json_path = Path(json_path_str).expanduser()
        if not json_path.is_file():
            print(f"Skipping '{label}': JSON file not found at {json_path}")
            continue

        safe_label = sanitize_filename(label)
        out_dir = target / safe_label
        out_dir.mkdir(parents=True, exist_ok=True)

        # Copy the JSON file
        dest_json = out_dir / json_path.name
        shutil.copy2(json_path, dest_json)
        print(f"Exported '{label}' -> {out_dir}")

        # Copy associated .npz files in the same directory by default
        if not args.no_npz:
            parent = json_path.parent
            npz_files = list(parent.glob("*.npz"))
            if npz_files:
                for npz in npz_files:
                    shutil.copy2(npz, out_dir / npz.name)
                print(f"  Copied {len(npz_files)} .npz files.")


if __name__ == "__main__":
    main()

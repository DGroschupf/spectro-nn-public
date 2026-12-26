#!/usr/bin/env python3
"""Compare recon total activity vs SMI/zpvc truth total per patient.

Why this exists
---------------
The evaluation RC (recovery coefficient) is
``mean(recon[organ]) / mean(target[organ])``.
``recon`` (network input) is absolutely calibrated via the SIMIND
``calibration_factor`` (counts -> Bq). ``target`` (``true_act_conc``,
``use_pvc_target=true``) is the zero-PVC recon whose absolute scale is *thrown
away* and re-anchored so its total activity equals the SMI map total (see
``network_prep.algorithm.zpvc_to_activity_concentration``).

So input RC sitting systematically above 1.0 means the recon's absolute
calibration is hotter than the SMI-anchored truth. This script quantifies that
global offset per patient.

The ratio ``sum(recon) / sum(truth)`` is dimensionless: voxel volume cancels, so no
spacing metadata is needed for the gap itself. ``--vox-ml`` only adds absolute totals.

Usage
-----
    python scripts/check_calibration_gap.py DATA_DIR [--glob '**/*.npz'] [--vox-ml V]

    # explicit keys
    python scripts/check_calibration_gap.py DATA_DIR \
        --recon-key recon_noiseless_act_conc --truth-key smi_map
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Candidate keys tried in order when one is not given explicitly.
_RECON_KEYS = (
    "recon_act_conc",
    "recon_noiseless_act_conc",
    "recon_noisy_act_conc",
)
_TRUTH_KEYS = ("true_act_conc", "smi_map")
_BODY_KEYS = ("segmentation_body",)


def _pick(
    npz: np.lib.npyio.NpzFile,
    explicit: str | None,
    candidates: tuple[str, ...],
) -> str:
    """Return the key to use: the explicit one, else first present candidate."""
    if explicit is not None:
        if explicit not in npz:
            raise KeyError(f"key '{explicit}' not in {list(npz.keys())}")
        return explicit
    for k in candidates:
        if k in npz:
            return k
    raise KeyError(f"none of {candidates} found in {list(npz.keys())}")


def _stats(path: Path, args: argparse.Namespace) -> dict[str, float | str]:
    """Compute calibration-gap stats for one NPZ patient archive."""
    npz = np.load(path, allow_pickle=True)
    rk = _pick(npz, args.recon_key, _RECON_KEYS)
    tk = _pick(npz, args.truth_key, _TRUTH_KEYS)
    recon = npz[rk].astype(np.float64)
    truth = npz[tk].astype(np.float64)

    try:
        body = npz[_pick(npz, args.body_key, _BODY_KEYS)] > 0
    except KeyError:
        body = np.ones(recon.shape, dtype=bool)

    rs_all, ts_all = recon.sum(), truth.sum()
    rs_body, ts_body = recon[body].sum(), truth[body].sum()
    out: dict[str, float | str] = {
        "patient": path.stem,
        "recon_key": rk,
        "truth_key": tk,
        "ratio_whole": rs_all / ts_all if ts_all else float("nan"),
        "ratio_body": rs_body / ts_body if ts_body else float("nan"),
    }
    if args.vox_ml is not None:
        # concentration (kBq/ml) * vox (ml) -> kBq; / 1000 -> MBq
        out["recon_MBq_body"] = rs_body * args.vox_ml / 1e3
        out["truth_MBq_body"] = ts_body * args.vox_ml / 1e3
    return out


def main(argv: list[str] | None = None) -> int:
    """Report the calibration gap for every patient under *data_dir*."""
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "data_dir", type=Path, help="Directory containing patient NPZ archives."
    )
    p.add_argument(
        "--glob",
        default="**/*.npz",
        help="Glob under data_dir (default: %(default)s).",
    )
    p.add_argument(
        "--recon-key", default=None, help=f"Recon key (auto-tries {_RECON_KEYS})."
    )
    p.add_argument(
        "--truth-key", default=None, help=f"Truth key (auto-tries {_TRUTH_KEYS})."
    )
    p.add_argument(
        "--body-key",
        default=None,
        help=f"Body-mask key (auto-tries {_BODY_KEYS}).",
    )
    p.add_argument(
        "--vox-ml",
        type=float,
        default=None,
        help="Voxel volume (ml) for absolute MBq totals.",
    )
    args = p.parse_args(argv)

    files = sorted(args.data_dir.glob(args.glob))
    if not files:
        print(f"No NPZ matched {args.data_dir / args.glob}", file=sys.stderr)
        return 1

    rows = []
    for f in files:
        try:
            rows.append(_stats(f, args))
        except (KeyError, ValueError) as e:
            print(f"skip {f.name}: {e}", file=sys.stderr)

    if not rows:
        return 1

    has_mbq = "recon_MBq_body" in rows[0]
    hdr = f"{'patient':<16}{'ratio_body':>12}{'ratio_whole':>13}"
    if has_mbq:
        hdr += f"{'recon_MBq':>12}{'truth_MBq':>12}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        line = f"{r['patient']:<16}{r['ratio_body']:>12.4f}{r['ratio_whole']:>13.4f}"
        if has_mbq:
            line += f"{r['recon_MBq_body']:>12.1f}{r['truth_MBq_body']:>12.1f}"
        print(line)

    rb = np.array([r["ratio_body"] for r in rows], dtype=float)
    rw = np.array([r["ratio_whole"] for r in rows], dtype=float)
    print("-" * len(hdr))
    print(f"{'MEAN':<16}{np.nanmean(rb):>12.4f}{np.nanmean(rw):>13.4f}")
    print(f"{'STD':<16}{np.nanstd(rb):>12.4f}{np.nanstd(rw):>13.4f}")
    print(
        f"\nratio_body mean = {np.nanmean(rb):.4f}  "
        f"-> input global RC offset ~{(np.nanmean(rb) - 1) * 100:+.1f}%  "
        f"(keys: recon='{rows[0]['recon_key']}', truth='{rows[0]['truth_key']}')"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Compare explicit MRtrix endpoint radii with one historical raw SIFT2 CSV."""

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def read_connectome(path: Path) -> np.ndarray:
    matrix = np.loadtxt(path, delimiter=",", ndmin=2)
    if matrix.shape[0] != matrix.shape[1] or not np.isfinite(matrix).all():
        raise ValueError(f"Expected a finite, square connectome CSV: {path}")
    return matrix


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tractogram", type=Path, required=True)
    parser.add_argument("--parcellation", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True,
                        help="Original raw SIFT2 CSV, before parcel filtering or residualization")
    parser.add_argument("--tck2connectome", default="tck2connectome",
                        help="MRtrix executable from the study software environment")
    args = parser.parse_args()
    for path in (args.tractogram, args.parcellation, args.weights, args.reference):
        if not path.is_file():
            parser.error(f"Input file not found: {path}")

    reference = read_connectome(args.reference)
    print(f"Reference matrix: {reference.shape[0]} × {reference.shape[1]}")
    matching_radii = []
    with tempfile.TemporaryDirectory(prefix="scgm-radius-audit-") as directory:
        for radius in (2, 4):
            output = Path(directory) / f"sift2_{radius}mm.csv"
            subprocess.run(
                [
                    args.tck2connectome, str(args.tractogram), str(args.parcellation),
                    str(output), "-tck_weights_in", str(args.weights),
                    "-assignment_radial_search", str(radius), "-symmetric",
                    "-zero_diagonal", "-nthreads", "1", "-quiet",
                ],
                check=True,
            )
            generated = read_connectome(output)
            if generated.shape != reference.shape:
                print(f"{radius} mm: matrix shape differs ({generated.shape}).")
                continue

            exact = np.array_equal(reference, generated)
            close = np.isclose(reference, generated, rtol=1e-6, atol=1e-8)
            max_delta = np.max(np.abs(reference - generated))
            print(
                f"{radius} mm: exact={exact}; all_close={close.all()}; "
                f"entries_outside_tolerance={np.count_nonzero(~close)}; "
                f"max_abs_difference={max_delta:.8g}"
            )
            if close.all():
                matching_radii.append(radius)

    if len(matching_radii) == 1:
        print(f"Only {matching_radii[0]} mm reproduced this reference within tolerance.")
        print("Verify against the original commands and another representative scan.")
        return 0
    if matching_radii:
        print("Both radii reproduced this reference. It cannot distinguish the radii.")
    else:
        print("Neither radius reproduced this reference. Verify the inputs and original flags.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

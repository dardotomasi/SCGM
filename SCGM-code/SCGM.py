#!/usr/bin/env python3
"""
#################################Disclaimer####################################################

This software is distributed for research and educational purposes on an “as is” basis, without 
warranties of any kind, express or implied, including warranties of merchantability, fitness 
for a particular purpose, accuracy, reliability, or noninfringement. The author, the Laboratory 
of Neuroimaging, the National Institute on Alcohol Abuse and Alcoholism, the National Institutes 
of Health, and the United States Government assume no responsibility for errors, omissions, data 
loss, computational failures, or any direct, indirect, incidental, special, consequential, or 
other damages arising from the use, modification, redistribution, or interpretation of this 
software or its outputs. Users are solely responsible for validating the software for their data, 
computing environment, scientific application, and regulatory requirements. The software is not 
intended for clinical diagnosis, treatment, or other clinical decision-making. Redistribution 
should retain the original attribution, documentation, and this disclaimer.
###############################################################################################

                      Structural Connectivity Gradient Pipeline

This software provides a unified Python workflow for generating subject-level and group-level 
structural connectivity gradients from existing QSIRecon and MRtrix3 tractography derivatives. 
The pipeline creates SIFT2-weighted, mean streamline-length, and streamline-count connectomes; 
residualizes SIFT2 connectivity for streamline length and parcel size; standardizes matrix and 
parcel metadata in MATLAB files; computes diffusion-map embeddings at the subject, session, 
and group levels; and exports gradient results in tabular, NumPy, MATLAB, and CIFTI formats. 
The workflow supports configurable datasets, parcellations, missing parcels, numbers of 
gradient components, diffusion-map alpha values, row-wise edge-density thresholds, output modes, 
subject lists, and independent execution of subject-level or group-level stages. It is intended 
to improve reproducibility and simplify large-scale structural connectome analyses on 
high-performance computing systems. The software assumes that tractography has already been 
completed and does not estimate fiber-orientation distributions or generate streamlines. 

  Developed by D. Tomasi, Laboratory of Neuroimaging (LNI), National Institute on Alcohol 
          Abuse and Alcoholism (NIAAA), National Institutes of Health (NIH).
                                  Date: 08-01-2026.


Unified structural-connectivity gradient pipeline.

Stages
------
1. Build SIFT2, mean-length, and count connectomes with MRtrix tck2connectome.
2. Residualize SIFT2 edge weights for streamline length and parcel size.
3. Write generic and atlas-compatible MATLAB keys.
4. Compute subject/session diffusion-map gradients.
5. Average residualized connectomes.
6. Compute group-level diffusion-map gradients.

Command-line options configure datasets, parcellations, path layouts, and
embedding parameters. Supply verified study settings for reproducibility.

Available stages
--stage connectome
--stage residualize
--stage subject-gradients
--stage subjects
--stage group
--stage all

Parameters that can now be changed
--atlas-name Schaefer400
--n-template-parcels 400
--missing-parcels ""
--alpha 0.5
--top-percent 10
--n-components 50
--output-mode positive
--no-length
--no-size

Software Requirements

The pipeline requires Python 3.9 or later and the following Python packages: NumPy, pandas, SciPy, 
NiBabel, scikit-learn, and mapalign. MRtrix3 must be installed and available in the execution 
environment because structural connectomes are generated with `tck2connectome`. Standard Unix 
utilities, including Bash, gzip/gunzip, and core file-management commands, are also required. 
A SLURM environment is optional; when available, the pipeline can use `SLURM_CPUS_PER_TASK` to 
determine the number of processing threads. QSIRecon-derived tractography files, SIFT2 streamline 
weights, and subject-space parcellation images must already exist before the pipeline is run. 
Creation of CIFTI `.pscalar.nii` outputs additionally requires a compatible parcel-scalar template 
readable by NiBabel.

-------------------------------------------------------------------------------------------------
See README.md for portable invocation and release provenance.
Use --assignment-radial-search-mm to record an explicit endpoint radius.
When omitted, endpoint assignment uses the installed MRtrix default.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import shlex
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.io import loadmat, savemat
from scipy.linalg import lstsq
from sklearn.metrics import pairwise_distances

try:
    from mapalign import embed
except ImportError:
    embed = None

LOG = logging.getLogger("sc-gradient-pipeline")

DEFAULT_ATLAS_TEMPLATE = (
    "{qsirecon_root}/{sub}/{ses}/dwi/"
    "{sub}_{ses}_run-{run}_space-{space}_seg-{atlas}_dseg.nii.gz"
)


@dataclass(frozen=True)
class DatasetLayout:
    qsirecon_root: Path
    tractography_root: Path
    connectome_root: Path
    residual_root: Path
    gradient_root: Path
    group_root: Path
    atlas_name: str
    space: str
    run: str
    tractography_model: str


@dataclass(frozen=True)
class AtlasSpec:
    atlas_tsv: Path
    gradient_template: Path
    atlas_file_template: str
    n_template_parcels: int
    missing_parcels: tuple[int, ...]
    parcel_crosswalk: Path | None = None


def normalize_entity(value: str | int, prefix: str, width: int = 2) -> str:
    text = str(value).strip()
    if text.startswith(prefix + "-"):
        return text
    if text.isdigit():
        text = text.zfill(width)
    return f"{prefix}-{text}"


def entity_value(label: str) -> str:
    return label.split("-", 1)[1]


def parse_int_list(text: str) -> tuple[int, ...]:
    if not text.strip():
        return ()
    return tuple(sorted({int(x.strip()) for x in text.split(",") if x.strip()}))


def discover_entities(root: Path, prefix: str) -> list[str]:
    return sorted(p.name for p in root.glob(f"{prefix}-*") if p.is_dir())


def read_subjects_file(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Subjects file not found: {path}")
    values = []
    for line in path.read_text().splitlines():
        text = line.strip()
        if text and not text.startswith("#"):
            values.append(normalize_entity(text, "sub"))
    return values


def run_command(command: Sequence[str], dry_run: bool = False) -> None:
    LOG.info("RUN: %s", shlex.join(command))
    if not dry_run:
        subprocess.run(command, check=True)


def ensure_file(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {description}: {path}")


def read_atlas_table(path: Path) -> pd.DataFrame:
    table = pd.read_csv(path, sep="\t")
    if not {"index", "label"}.issubset(table.columns):
        raise ValueError(f"Atlas TSV must contain index and label columns: {path}")
    table = table.copy()
    table["index"] = table["index"].astype(int)
    table["label"] = table["label"].astype(str)
    table = table.sort_values("index").reset_index(drop=True)
    if table["index"].duplicated().any():
        duplicates = table.loc[table["index"].duplicated(), "index"].tolist()
        raise ValueError(f"Duplicate atlas IDs in {path}: {duplicates}")
    return table


def load_square_csv(path: Path) -> np.ndarray:
    matrix = np.asarray(np.loadtxt(path, delimiter=","), dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Expected square matrix, got {matrix.shape}: {path}")
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    matrix = 0.5 * (matrix + matrix.T)
    np.fill_diagonal(matrix, 0.0)
    return matrix


def subset_matrix_to_atlas_ids(
    matrix: np.ndarray,
    atlas_ids: np.ndarray,
) -> np.ndarray:
    """Map an MRtrix connectome to the exact ordered IDs in the atlas TSV.

    MRtrix sizes a connectome according to the maximum positive label. Thus an
    atlas with IDs 1..333 and 335..386 produces a 386x386 matrix, even though it
    contains only 385 parcels. In that case, this function removes the unused
    row/column 334. If the matrix already has len(atlas_ids) rows, it is assumed
    to be in TSV order and is returned unchanged.
    """
    matrix = np.asarray(matrix, dtype=float)
    atlas_ids = np.asarray(atlas_ids, dtype=int).ravel()

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Connectivity matrix is not square: {matrix.shape}")
    if atlas_ids.size == 0 or np.any(atlas_ids < 1):
        raise ValueError("Atlas IDs must be nonempty positive integers")

    if matrix.shape[0] == len(atlas_ids):
        out = matrix.copy()
    elif matrix.shape[0] >= int(atlas_ids.max()):
        rows = atlas_ids - 1
        out = matrix[np.ix_(rows, rows)]
        removed = sorted(set(range(1, matrix.shape[0] + 1)) - set(atlas_ids.tolist()))
        if removed:
            LOG.info("Removed matrix rows/columns absent from atlas TSV: %s", removed)
    else:
        raise ValueError(
            f"Matrix dimension {matrix.shape[0]} is incompatible with "
            f"{len(atlas_ids)} atlas IDs (maximum ID={atlas_ids.max()})"
        )

    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    out = 0.5 * (out + out.T)
    np.fill_diagonal(out, 0.0)
    return out


def repair_sizes(sizes: np.ndarray) -> np.ndarray:
    out = np.asarray(sizes, dtype=float).copy()
    valid = np.isfinite(out) & (out > 0)
    if not np.any(valid):
        raise ValueError("No valid parcel sizes found")
    if np.any(~valid):
        LOG.warning(
            "Replacing %d missing/zero parcel sizes with the median valid size",
            int(np.sum(~valid)),
        )
        out[~valid] = np.nanmedian(out[valid])
    return out


def load_parcel_sizes(parcellation: Path, region_ids: np.ndarray) -> np.ndarray:
    img = nib.load(str(parcellation))
    data = np.rint(np.asanyarray(img.dataobj)).astype(int)
    sizes = np.array(
        [np.count_nonzero(data == int(parcel_id)) for parcel_id in region_ids],
        dtype=float,
    )
    sizes[sizes <= 0] = np.nan
    return repair_sizes(sizes)


def residualize_edges(
    connectivity: np.ndarray,
    mean_length: np.ndarray,
    sizes: np.ndarray | None,
    use_length: bool,
    use_size: bool,
    output_mode: str,
) -> tuple[np.ndarray, pd.DataFrame, dict[str, object]]:
    if connectivity.shape != mean_length.shape:
        raise ValueError(
            f"Connectivity and mean-length matrices differ: "
            f"{connectivity.shape} vs {mean_length.shape}"
        )

    n = connectivity.shape[0]
    iu, ju = np.triu_indices(n, k=1)
    weights = connectivity[iu, ju]
    lengths = mean_length[iu, ju]
    y = np.log1p(np.maximum(weights, 0.0))

    columns = [np.ones_like(y)]
    names = ["intercept"]
    valid = np.isfinite(y)

    if use_length:
        good = np.isfinite(lengths) & (lengths > 0)
        if not np.any(good):
            raise ValueError("No positive mean streamline lengths")
        safe = lengths.copy()
        safe[~good] = np.nanmedian(lengths[good])
        columns.append(np.log(safe))
        names.append("log_mean_streamline_length")
        valid &= np.isfinite(safe) & (safe > 0)

    if use_size:
        if sizes is None:
            raise ValueError("Parcel sizes are required when size residualization is enabled")
        sizes = repair_sizes(sizes)
        pair_size = np.sqrt(sizes[iu] * sizes[ju])
        good = np.isfinite(pair_size) & (pair_size > 0)
        if not np.any(good):
            raise ValueError("No positive parcel-size products")
        safe = pair_size.copy()
        safe[~good] = np.nanmedian(pair_size[good])
        columns.append(np.log(safe))
        names.append("log_sqrt_parcel_size_product")
        valid &= np.isfinite(safe) & (safe > 0)

    design = np.column_stack(columns)
    valid &= np.all(np.isfinite(design), axis=1)
    yv = y[valid]
    xv = design[valid]
    if yv.size == 0:
        raise ValueError("No valid edges remain for residualization")

    beta, _, _, _ = lstsq(xv, yv)
    fitted = xv @ beta
    residuals = yv - fitted

    all_residuals = np.full_like(y, np.nan, dtype=float)
    all_residuals[valid] = residuals

    if output_mode == "signed":
        edge_values = np.nan_to_num(all_residuals, nan=0.0)
    elif output_mode == "positive":
        edge_values = np.where(
            np.isfinite(all_residuals), np.maximum(all_residuals, 0.0), 0.0
        )
    elif output_mode == "shifted":
        minimum = np.nanmin(all_residuals)
        edge_values = np.where(
            np.isfinite(all_residuals), all_residuals - minimum, 0.0
        )
    elif output_mode == "zpositive":
        sd = np.nanstd(all_residuals, ddof=1)
        if not np.isfinite(sd) or sd == 0:
            raise ValueError("Cannot z-score residuals with zero or invalid SD")
        z = (all_residuals - np.nanmean(all_residuals)) / sd
        edge_values = np.where(np.isfinite(z), np.maximum(z, 0.0), 0.0)
    else:
        raise ValueError(f"Unknown output mode: {output_mode}")

    out = np.zeros_like(connectivity, dtype=float)
    out[iu, ju] = edge_values
    out[ju, iu] = edge_values
    np.fill_diagonal(out, 0.0)

    ss_res = float(np.sum((yv - fitted) ** 2))
    ss_tot = float(np.sum((yv - np.mean(yv)) ** 2))
    summary: dict[str, object] = {
        "n_nodes": n,
        "n_edges_total": int(len(y)),
        "n_edges_used": int(len(yv)),
        "r2_geometry_model": 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan,
        "output_mode": output_mode,
        "use_length": use_length,
        "use_size": use_size,
    }
    coefficients = pd.DataFrame({"term": names, "beta": beta})
    return out, coefficients, summary


def save_residual_mat(
    path: Path,
    matrix: np.ndarray,
    atlas_name: str,
    region_ids: np.ndarray,
    region_labels: Sequence[str],
    metadata: dict[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = np.array([[label] for label in region_labels], dtype=object)
    ids = np.asarray(region_ids, dtype=int).reshape(-1, 1)
    atlas_key = re.sub(r"[^A-Za-z0-9_]", "", atlas_name)

    payload: dict[str, object] = {
        "connectivity": matrix,
        "C_resid_length_size": matrix,
        "region_ids": ids,
        "region_labels": labels,
        f"atlas_{atlas_key}_region_ids": ids,
        f"atlas_{atlas_key}_region_labels": labels,
        "n_nodes": np.array([[matrix.shape[0]]], dtype=np.int32),
    }
    for key, value in metadata.items():
        if isinstance(value, (int, float, bool, np.integer, np.floating)):
            payload[key] = np.array([[value]])
        else:
            payload[key] = str(value)
    savemat(path, payload, do_compression=True)


def threshold_top_percent(matrix: np.ndarray, percent: float) -> np.ndarray:
    if percent >= 100:
        return matrix.copy()
    if not (0 < percent <= 100):
        raise ValueError("--top-percent must be in (0, 100]")
    out = np.zeros_like(matrix)
    for i, row in enumerate(matrix):
        positive = row[row > 0]
        if positive.size:
            cutoff = np.percentile(positive, 100 - percent)
            keep = row >= cutoff
            out[i, keep] = row[keep]
    return out


def compute_gradients(
    matrix: np.ndarray,
    alpha: float,
    n_components: int,
    top_percent: float,
) -> tuple[np.ndarray, np.ndarray | None]:
    if embed is None:
        raise RuntimeError("mapalign is required: python -m pip install mapalign")

    work = np.nan_to_num(
        np.asarray(matrix, dtype=float), nan=0.0, posinf=0.0, neginf=0.0
    )
    work[work < 0] = 0.0
    work = threshold_top_percent(work, top_percent)
    work = 0.5 * (work + work.T)

    zero_rows = np.where(np.sum(work > 0, axis=1) == 0)[0]
    if zero_rows.size:
        LOG.warning(
            "%d parcels have zero retained edges after thresholding: %s",
            len(zero_rows),
            (zero_rows + 1).tolist(),
        )

    affinity = 1.0 - pairwise_distances(work, metric="cosine")
    affinity = np.nan_to_num(affinity, nan=0.0, posinf=0.0, neginf=0.0)
    affinity = 0.5 * (affinity + 1.0)
    affinity = 0.5 * (affinity + affinity.T)

    max_components = max(1, matrix.shape[0] - 1)
    actual_components = min(n_components, max_components)
    gradients, result = embed.compute_diffusion_map(
        affinity,
        alpha=alpha,
        n_components=actual_components,
        return_result=True,
    )
    eigenvalues = result.get("lambdas") if isinstance(result, dict) else None
    return np.asarray(gradients), eigenvalues


def extract_mat_labels(raw: np.ndarray) -> list[str]:
    labels: list[str] = []
    for item in np.asarray(raw).ravel():
        while isinstance(item, np.ndarray) and item.size == 1:
            item = item.item()
        labels.append(str(item))
    return labels


def choose_square_matrix(
    mat: dict[str, object],
    requested: str | None,
) -> tuple[str, np.ndarray]:
    preferred = [requested] if requested else []
    preferred += [
        "connectivity",
        "C_resid_length_size",
        "mean_connectivity",
        "group_mean_connectivity",
    ]
    seen: set[str] = set()
    for key in preferred + [k for k in mat if not k.startswith("__")]:
        if not key or key in seen or key not in mat:
            continue
        seen.add(key)
        arr = np.asarray(mat[key])
        if (
            arr.ndim == 2
            and arr.shape[0] == arr.shape[1]
            and np.issubdtype(arr.dtype, np.number)
        ):
            return key, arr.astype(float)
    raise ValueError("No suitable square connectivity matrix found in MAT file")


def output_atlas_table(atlas: AtlasSpec) -> pd.DataFrame:
    """Return the row order required by the CIFTI template.

    For atlases such as Gordon333Ext, the TSV has the same number of rows as the
    CIFTI template and may use nonconsecutive IDs; TSV order is retained.

    For an atlas such as iCSC438, the TSV may contain only 437 present parcels,
    while the template contains 438 rows and parcel 419 is explicitly missing.
    In that case, a complete sequential 1..438 table is constructed.
    """
    table = read_atlas_table(atlas.atlas_tsv)
    if atlas.parcel_crosswalk is not None:
        crosswalk = read_atlas_table(atlas.parcel_crosswalk)
        if not np.array_equal(crosswalk["index"], np.arange(1, atlas.n_template_parcels + 1)):
            raise ValueError("Crosswalk index must list every CIFTI position in sequence")
        if "volume_index" not in crosswalk:
            raise ValueError("Parcel crosswalk must contain a volume_index column")
        volume_ids = crosswalk["volume_index"].dropna().to_numpy(dtype=float)
        if not np.array_equal(np.sort(volume_ids), table["index"].to_numpy()):
            raise ValueError("Crosswalk must map each volumetric atlas ID exactly once")
        missing = set(crosswalk.loc[crosswalk["volume_index"].isna(), "index"])
        if missing != set(atlas.missing_parcels):
            raise ValueError("Crosswalk empty positions must match --missing-parcels")
        return crosswalk

    if len(table) == atlas.n_template_parcels:
        return table

    missing = set(atlas.missing_parcels)
    expected_present = atlas.n_template_parcels - len(missing)
    if len(table) == expected_present:
        mapping = dict(zip(table["index"], table["label"]))
        return pd.DataFrame(
            {
                "index": np.arange(1, atlas.n_template_parcels + 1, dtype=int),
                "label": [
                    mapping.get(i, f"MISSING_{i}")
                    for i in range(1, atlas.n_template_parcels + 1)
                ],
            }
        )

    raise ValueError(
        f"Atlas TSV contains {len(table)} rows, but template expects "
        f"{atlas.n_template_parcels}. Missing parcels={sorted(missing)}"
    )


def expand_gradients(
    gradients: np.ndarray,
    region_ids: np.ndarray,
    atlas: AtlasSpec,
) -> tuple[pd.DataFrame, np.ndarray]:
    region_ids = np.asarray(region_ids, dtype=int).ravel()
    if gradients.shape[0] != len(region_ids):
        raise ValueError(
            f"Gradient rows ({gradients.shape[0]}) do not match region IDs "
            f"({len(region_ids)})"
        )

    out_table = output_atlas_table(atlas)
    source_ids = out_table["volume_index"] if atlas.parcel_crosswalk else out_table["index"]
    id_to_row = {int(parcel_id): row for row, parcel_id in source_ids.dropna().items()}
    invalid = sorted(set(region_ids.tolist()) - set(id_to_row))
    if invalid:
        raise ValueError(f"Connectome region IDs absent from output atlas: {invalid}")

    full = np.full(
        (len(out_table), gradients.shape[1]),
        np.nan,
        dtype=float,
    )
    for source_row, parcel_id in enumerate(region_ids):
        full[id_to_row[int(parcel_id)], :] = gradients[source_row, :]
    return out_table, full


def save_pscalar(template: Path, gradients: np.ndarray, out_file: Path) -> None:
    template_img = nib.load(str(template))
    parcel_axis = template_img.header.get_axis(1)
    n_parcels = len(parcel_axis.name)
    if gradients.shape[0] != n_parcels:
        raise ValueError(
            f"Template has {n_parcels} parcels, but gradient table has "
            f"{gradients.shape[0]} rows"
        )

    scalar_axis = nib.cifti2.ScalarAxis(
        [f"G{i + 1}" for i in range(gradients.shape[1])]
    )
    image = nib.Cifti2Image(
        gradients.T.astype(np.float32),
        header=nib.cifti2.Cifti2Header.from_axes((scalar_axis, parcel_axis)),
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    nib.save(image, str(out_file))


def subject_paths(
    layout: DatasetLayout,
    atlas: AtlasSpec,
    sub: str,
    ses: str,
) -> dict[str, Path]:
    values = {
        "sub": sub,
        "ses": ses,
        "sub_id": entity_value(sub),
        "ses_id": entity_value(ses),
        "run": layout.run,
        "space": layout.space,
        "atlas": layout.atlas_name,
        "model": layout.tractography_model,
        "qsirecon_root": str(layout.qsirecon_root),
        "tractography_root": str(layout.tractography_root),
        "connectome_root": str(layout.connectome_root),
        "residual_root": str(layout.residual_root),
        "gradient_root": str(layout.gradient_root),
    }
    dwi_tract = layout.tractography_root / sub / ses / "dwi"
    dwi_conn = layout.connectome_root / sub / ses / "dwi"
    dwi_res = layout.residual_root / sub / ses / "dwi"
    dwi_grad = layout.gradient_root / sub / ses / "dwi"
    stem = f"{sub}_{ses}_run-{layout.run}_space-{layout.space}"
    residual_prefix = f"{stem}_connectivity_sift2_resid_length_size"

    return {
        "tck": dwi_tract
        / f"{stem}_model-{layout.tractography_model}_streamlines.tck",
        "tck_gz": dwi_tract
        / f"{stem}_model-{layout.tractography_model}_streamlines.tck.gz",
        "sift2": dwi_tract / f"{stem}_model-sift2_streamlineweights.csv",
        "parcellation": Path(atlas.atlas_file_template.format(**values)),
        "connectome_dir": dwi_conn,
        "sift2_csv": dwi_conn / "connectome_sift2.csv",
        "length_csv": dwi_conn / "connectome_meanlength.csv",
        "count_csv": dwi_conn / "connectome_count.csv",
        "residual_dir": dwi_res,
        "residual_prefix": dwi_res / residual_prefix,
        "gradient_dir": dwi_grad,
        "gradient_prefix": dwi_grad
        / f"{sub}_{ses}_{layout.atlas_name}_scgrad",
    }


def build_connectomes(
    paths: dict[str, Path],
    threads: int,
    dry_run: bool,
    skip_existing: bool,
    assignment_radial_search_mm: float | None = None,
) -> None:
    paths["connectome_dir"].mkdir(parents=True, exist_ok=True)
    if paths["tck_gz"].exists() and not paths["tck"].exists():
        run_command(["gunzip", str(paths["tck_gz"])], dry_run=dry_run)

    ensure_file(paths["tck"], "tractogram")
    ensure_file(paths["sift2"], "SIFT2 weights")
    ensure_file(paths["parcellation"], "parcellation")

    commands = [
        (
            paths["sift2_csv"],
            [
                "tck2connectome",
                str(paths["tck"]),
                str(paths["parcellation"]),
                str(paths["sift2_csv"]),
                "-tck_weights_in",
                str(paths["sift2"]),
                "-out_assignments",
                str(paths["connectome_dir"] / "assignments_sift2.txt"),
            ],
        ),
        (
            paths["length_csv"],
            [
                "tck2connectome",
                str(paths["tck"]),
                str(paths["parcellation"]),
                str(paths["length_csv"]),
                "-out_assignments",
                str(paths["connectome_dir"] / "assignments_meanlength.txt"),
                "-scale_length",
                "-stat_edge",
                "mean",
            ],
        ),
        (
            paths["count_csv"],
            [
                "tck2connectome",
                str(paths["tck"]),
                str(paths["parcellation"]),
                str(paths["count_csv"]),
                "-out_assignments",
                str(paths["connectome_dir"] / "assignments_count.txt"),
            ],
        ),
    ]

    for output, command in commands:
        if skip_existing and output.exists():
            LOG.info("SKIP existing: %s", output)
            continue
        if assignment_radial_search_mm is not None:
            command += ["-assignment_radial_search", str(assignment_radial_search_mm)]
        command += [
            "-symmetric",
            "-zero_diagonal",
            "-nthreads",
            str(threads),
            "-force",
        ]
        run_command(command, dry_run=dry_run)


def residualize_subject(
    paths: dict[str, Path],
    atlas: AtlasSpec,
    atlas_name: str,
    output_mode: str,
    use_length: bool,
    use_size: bool,
    skip_existing: bool,
    provenance: dict[str, object],
) -> Path:
    output = Path(str(paths["residual_prefix"]) + f"_{output_mode}.mat")
    if skip_existing and output.exists():
        LOG.info("SKIP existing: %s", output)
        return output

    ensure_file(paths["sift2_csv"], "SIFT2 connectome")
    if use_length:
        ensure_file(paths["length_csv"], "mean-length connectome")
    if use_size:
        ensure_file(paths["parcellation"], "parcellation")

    atlas_table = read_atlas_table(atlas.atlas_tsv)
    atlas_ids = atlas_table["index"].to_numpy(dtype=int)
    atlas_labels = atlas_table["label"].tolist()

    raw_connectivity = load_square_csv(paths["sift2_csv"])
    connectivity = subset_matrix_to_atlas_ids(raw_connectivity, atlas_ids)

    if use_length:
        raw_length = load_square_csv(paths["length_csv"])
        mean_length = subset_matrix_to_atlas_ids(raw_length, atlas_ids)
    else:
        mean_length = np.ones_like(connectivity)

    sizes = (
        load_parcel_sizes(paths["parcellation"], atlas_ids)
        if use_size
        else None
    )

    residualized, coefficients, summary = residualize_edges(
        connectivity,
        mean_length,
        sizes,
        use_length,
        use_size,
        output_mode,
    )

    metadata = {
        **provenance,
        **summary,
        "atlas_tsv": str(atlas.atlas_tsv),
        "parcellation": str(paths["parcellation"]),
        "sift2_connectome": str(paths["sift2_csv"]),
        "mean_length_connectome": str(paths["length_csv"]) if use_length else "",
    }
    save_residual_mat(
        output,
        residualized,
        atlas_name,
        atlas_ids,
        atlas_labels,
        metadata,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    coefficients.to_csv(
        output.with_name(output.stem + "_coefficients.tsv"),
        sep="\t",
        index=False,
    )
    pd.DataFrame([summary]).to_csv(
        output.with_name(output.stem + "_summary.tsv"),
        sep="\t",
        index=False,
    )
    LOG.info("Saved residualized matrix: %s", output)
    return output


def gradient_from_mat(
    mat_file: Path,
    matrix_key: str | None,
    atlas: AtlasSpec,
    out_prefix: Path,
    alpha: float,
    n_components: int,
    top_percent: float,
    skip_existing: bool,
) -> None:
    pscalar_file = Path(str(out_prefix) + ".pscalar.nii")
    if skip_existing and pscalar_file.exists():
        LOG.info("SKIP existing: %s", pscalar_file)
        return

    ensure_file(mat_file, "connectivity MAT")
    mat = loadmat(mat_file)
    chosen_key, matrix = choose_square_matrix(mat, matrix_key)

    if "region_ids" not in mat:
        raise ValueError(f"Missing region_ids in {mat_file}")
    region_ids = np.asarray(mat["region_ids"]).ravel().astype(int)
    if matrix.shape[0] != len(region_ids):
        raise ValueError(
            f"Matrix shape {matrix.shape} does not match {len(region_ids)} region IDs"
        )

    gradients, eigenvalues = compute_gradients(
        matrix,
        alpha=alpha,
        n_components=n_components,
        top_percent=top_percent,
    )
    atlas_table, full_gradients = expand_gradients(gradients, region_ids, atlas)

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out_prefix) + "_gradients_present.npy", gradients)
    if eigenvalues is not None:
        np.save(str(out_prefix) + "_eigenvalues.npy", eigenvalues)

    label_index = "volume_index" if atlas.parcel_crosswalk else "index"
    labels_by_id = atlas_table.dropna(subset=[label_index]).set_index(label_index)["label"]
    present_table = pd.DataFrame(
        {
            "index": region_ids,
            "label": [labels_by_id.get(i, f"parcel_{i}") for i in region_ids],
        }
    )
    for i in range(gradients.shape[1]):
        present_table[f"G{i + 1}"] = gradients[:, i]
    present_table.to_csv(
        str(out_prefix) + "_gradients_present.tsv",
        sep="\t",
        index=False,
    )

    full_table = atlas_table.copy()
    for i in range(full_gradients.shape[1]):
        full_table[f"G{i + 1}"] = full_gradients[:, i]
    full_table.to_csv(
        str(out_prefix) + "_gradients_full.tsv",
        sep="\t",
        index=False,
    )

    save_pscalar(atlas.gradient_template, full_gradients, pscalar_file)
    LOG.info(
        "Saved gradients from key '%s': %s",
        chosen_key,
        pscalar_file,
    )


def average_matrices(
    files: Sequence[Path],
    matrix_key: str | None,
    output: Path,
) -> Path:
    matrices: list[np.ndarray] = []
    used: list[str] = []
    ref_ids: np.ndarray | None = None
    ref_labels: list[str] | None = None
    chosen_keys: list[str] = []

    for path in files:
        try:
            mat = loadmat(path)
            chosen_key, matrix = choose_square_matrix(mat, matrix_key)
            if "region_ids" not in mat or "region_labels" not in mat:
                raise ValueError("Missing region_ids or region_labels")
            ids = np.asarray(mat["region_ids"]).ravel().astype(int)
            labels = extract_mat_labels(np.asarray(mat["region_labels"]))
            if matrix.shape[0] != len(ids) or len(labels) != len(ids):
                raise ValueError("Matrix/ID/label dimensions do not agree")

            if ref_ids is None:
                ref_ids = ids.copy()
                ref_labels = labels
            elif not np.array_equal(ids, ref_ids):
                raise ValueError("Region IDs/order differ from the reference matrix")

            matrices.append(matrix)
            used.append(str(path))
            chosen_keys.append(chosen_key)
            LOG.info("Included in group mean: %s", path)
        except Exception as exc:
            LOG.warning("Skipped group input %s: %s", path, exc)

    if not matrices or ref_ids is None or ref_labels is None:
        raise RuntimeError("No valid residualized matrices were available for group averaging")

    stack = np.stack(matrices, axis=0)
    mean = np.nanmean(stack, axis=0)
    mean = 0.5 * (mean + mean.T)
    np.fill_diagonal(mean, 0.0)
    edge_count = np.isfinite(stack).sum(axis=0)

    output.parent.mkdir(parents=True, exist_ok=True)
    savemat(
        output,
        {
            "mean_connectivity": mean,
            "edge_count": edge_count,
            "n_subject_mats": np.array([[len(matrices)]], dtype=int),
            "region_ids": ref_ids.reshape(-1, 1),
            "region_labels": np.array([[x] for x in ref_labels], dtype=object),
            "source_files": np.array(used, dtype=object).reshape(-1, 1),
            "matrix_keys": np.array(chosen_keys, dtype=object).reshape(-1, 1),
        },
        do_compression=True,
    )
    LOG.info("Saved group mean from %d matrices: %s", len(matrices), output)
    return output


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--qsirecon-root", type=Path, required=True)
    parser.add_argument(
        "--tractography-root",
        type=Path,
        default=None,
        help="QSIRecon tractography derivative root; defaults to --qsirecon-root",
    )
    parser.add_argument("--connectome-root", type=Path, required=True)
    parser.add_argument("--residual-root", type=Path, required=True)
    parser.add_argument("--gradient-root", type=Path, required=True)
    parser.add_argument("--group-root", type=Path, required=True)
    parser.add_argument("--atlas-name", default="iCSC438")
    parser.add_argument("--atlas-tsv", type=Path, required=True)
    parser.add_argument("--gradient-template", type=Path, required=True)
    parser.add_argument(
        "--parcel-crosswalk",
        type=Path,
        help="TSV mapping CIFTI positions (index) to volumetric IDs (volume_index)",
    )
    parser.add_argument(
        "--atlas-file-template",
        default=DEFAULT_ATLAS_TEMPLATE,
        help=(
            "Optional Python format string for subject atlas. Available fields: "
            "{qsirecon_root}, {sub}, {ses}, {sub_id}, {ses_id}, {run}, "
            "{space}, and {atlas}."
        ),
    )
    parser.add_argument("--n-template-parcels", type=int, required=True)
    parser.add_argument(
        "--missing-parcels",
        default="",
        help="Comma-separated template parcel IDs absent from the TSV/matrix",
    )
    parser.add_argument("--space", default="ACPC")
    parser.add_argument("--run", default="01")
    parser.add_argument("--tractography-model", default="ifod2")
    parser.add_argument(
        "--subjects",
        nargs="*",
        default=None,
        help="Subject IDs, e.g. 01 or sub-01",
    )
    parser.add_argument(
        "--subjects-file",
        type=Path,
        default=None,
        help="Text file with one subject ID per line",
    )
    parser.add_argument(
        "--sessions",
        nargs="+",
        default=["01"],
        help="Session IDs, e.g. 01 or ses-01",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--assignment-radial-search-mm",
        type=float,
        default=None,
        help="Explicit MRtrix radial endpoint search radius in mm (default: installed MRtrix behavior)",
    )
    parser.add_argument(
        "--output-mode",
        choices=["positive", "signed", "shifted", "zpositive"],
        default="positive",
    )
    parser.add_argument("--no-length", action="store_true")
    parser.add_argument("--no-size", action="store_true")
    parser.add_argument("--matrix-key", default="connectivity")
    parser.add_argument("--n-components", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument(
        "--top-percent",
        type=float,
        default=10.0,
        help="Top percentage of positive edges retained per row",
    )
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=(
            "Build residualized structural connectomes and diffusion-map gradients."
        ),
    )
    add_common_arguments(parser)
    parser.add_argument(
        "--stage",
        choices=[
            "connectome",
            "residualize",
            "subject-gradients",
            "subjects",
            "group",
            "all",
        ],
        default="all",
        help="'subjects' runs connectome, residualization, and subject gradients",
    )
    parser.add_argument("--group-matrix", type=Path, default=None)
    parser.add_argument("--group-prefix", default=None)
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    radius = args.assignment_radial_search_mm
    if radius is not None and (not np.isfinite(radius) or radius <= 0):
        parser.error("--assignment-radial-search-mm must be a finite positive number")
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="[%(levelname)s] %(message)s",
    )

    if args.subjects and args.subjects_file:
        raise ValueError("Use either --subjects or --subjects-file, not both")

    tractography_root = args.tractography_root or args.qsirecon_root
    layout = DatasetLayout(
        qsirecon_root=args.qsirecon_root,
        tractography_root=tractography_root,
        connectome_root=args.connectome_root,
        residual_root=args.residual_root,
        gradient_root=args.gradient_root,
        group_root=args.group_root,
        atlas_name=args.atlas_name,
        space=args.space,
        run=args.run,
        tractography_model=args.tractography_model,
    )
    atlas = AtlasSpec(
        atlas_tsv=args.atlas_tsv,
        gradient_template=args.gradient_template,
        atlas_file_template=args.atlas_file_template,
        n_template_parcels=args.n_template_parcels,
        missing_parcels=parse_int_list(args.missing_parcels),
        parcel_crosswalk=args.parcel_crosswalk,
    )

    ensure_file(atlas.atlas_tsv, "atlas TSV")
    ensure_file(atlas.gradient_template, "gradient CIFTI template")
    template_img = nib.load(str(atlas.gradient_template))
    parcel_axis = template_img.header.get_axis(1)
    template_parcels = len(parcel_axis.name)
    if template_parcels != atlas.n_template_parcels:
        raise ValueError(
            f"--n-template-parcels={atlas.n_template_parcels}, but the CIFTI "
            f"template contains {template_parcels} parcels"
        )

    if atlas.parcel_crosswalk is not None:
        crosswalk = output_atlas_table(atlas)
        if not np.array_equal(crosswalk["label"].to_numpy(), parcel_axis.name):
            raise ValueError("Parcel crosswalk labels must match the CIFTI parcel axis")

    if args.subjects_file:
        subjects = read_subjects_file(args.subjects_file)
    elif args.subjects:
        subjects = [normalize_entity(x, "sub") for x in args.subjects]
    else:
        subjects = discover_entities(tractography_root, "sub")
    sessions = [normalize_entity(x, "ses") for x in args.sessions]

    if not subjects and args.stage not in {"group"}:
        raise RuntimeError(f"No subjects found below {tractography_root}")

    provenance = {
        "atlas_name": args.atlas_name,
        "alpha": args.alpha,
        "top_percent": args.top_percent,
        "n_components": args.n_components,
    }

    layout.group_root.mkdir(parents=True, exist_ok=True)
    with open(layout.group_root / "pipeline_parameters.json", "w") as stream:
        json.dump(
            {
                "layout": {k: str(v) for k, v in asdict(layout).items()},
                "atlas": {k: str(v) for k, v in asdict(atlas).items()},
                "arguments": vars(args),
            },
            stream,
            indent=2,
            default=str,
        )

    subject_stages = {
        "connectome": args.stage in {"connectome", "subjects", "all"},
        "residualize": args.stage in {"residualize", "subjects", "all"},
        "subject_gradients": args.stage
        in {"subject-gradients", "subjects", "all"},
    }

    failures: list[dict[str, str]] = []
    residual_files: list[Path] = []

    if args.stage != "group":
        for sub in subjects:
            for ses in sessions:
                LOG.info("Processing %s %s", sub, ses)
                paths = subject_paths(layout, atlas, sub, ses)
                try:
                    if subject_stages["connectome"]:
                        build_connectomes(
                            paths,
                            args.threads,
                            args.dry_run,
                            args.skip_existing,
                            assignment_radial_search_mm=args.assignment_radial_search_mm,
                        )

                    residual_file = Path(
                        str(paths["residual_prefix"]) + f"_{args.output_mode}.mat"
                    )
                    if subject_stages["residualize"]:
                        residual_file = residualize_subject(
                            paths,
                            atlas,
                            args.atlas_name,
                            args.output_mode,
                            not args.no_length,
                            not args.no_size,
                            args.skip_existing,
                            provenance,
                        )
                    if residual_file.exists():
                        residual_files.append(residual_file)

                    if subject_stages["subject_gradients"]:
                        ensure_file(residual_file, "residualized connectivity MAT")
                        gradient_from_mat(
                            residual_file,
                            args.matrix_key,
                            atlas,
                            paths["gradient_prefix"],
                            args.alpha,
                            args.n_components,
                            args.top_percent,
                            skip_existing=args.skip_existing,
                        )
                except Exception as exc:
                    LOG.exception("Failed %s %s", sub, ses)
                    failures.append(
                        {"subject": sub, "session": ses, "error": str(exc)}
                    )

    if args.stage in {"group", "all"}:
        try:
            if not residual_files:
                residual_files = sorted(
                    layout.residual_root.glob(
                        "sub-*/ses-*/dwi/"
                        f"*connectivity_sift2_resid_length_size_{args.output_mode}.mat"
                    )
                )
            group_matrix = args.group_matrix or (
                layout.group_root
                / f"mean_{args.atlas_name}_connectivity_{args.output_mode}.mat"
            )
            average_matrices(residual_files, args.matrix_key, group_matrix)
            prefix = args.group_prefix or f"group_mean_{args.atlas_name}_scgrad"
            gradient_from_mat(
                group_matrix,
                "mean_connectivity",
                atlas,
                layout.group_root / prefix,
                args.alpha,
                args.n_components,
                args.top_percent,
                skip_existing=args.skip_existing,
            )
        except Exception as exc:
            LOG.exception("Group-level processing failed")
            failures.append(
                {"subject": "GROUP", "session": "GROUP", "error": str(exc)}
            )

    if failures:
        failure_file = layout.group_root / "pipeline_failures.csv"
        with open(failure_file, "w", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=["subject", "session", "error"]
            )
            writer.writeheader()
            writer.writerows(failures)
        LOG.error(
            "Completed with %d failures; see %s", len(failures), failure_file
        )
        return 1

    LOG.info("Pipeline completed successfully")
    return 0


if __name__ == "__main__":
    sys.exit(main())

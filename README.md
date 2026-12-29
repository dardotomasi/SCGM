[README.md](https://github.com/user-attachments/files/36985617/README.md)
# Structural Connectivity Gradient Mapping (SCGM)

This repository contains the SCGM structural-gradient pipeline and its endpoint-radius audit tools. This release candidate archives the pipeline source. Separate downstream scripts used for manuscript statistics and figures and the complete study environment are still pending.

SCGM builds structural connectomes, residualizes edge weights for streamline length and parcel size, and estimates subject/session and group structural connectivity gradients. It uses existing tractograms, SIFT2 weights and subject-space parcellations. QSIPrep and QSIRecon preprocessing and tractography run upstream.

## Environment and inputs

- Python with the packages listed in `requirements.txt`, plus MRtrix3 with `tck2connectome` on the executable path. The dependency list is for installation. The exact study environment still needs to be recorded.
- For connectome construction, use the study tractogram, SIFT2 weights, and the matching subject-space atlas image for each scan.
- The iCSC-438 atlas and CIFTI template are separate inputs. Contact the paper’s corresponding author for access to the exact atlas volume, ordered label TSV, score-free CIFTI template, and parcel crosswalk, subject to applicable source terms. Pass the crosswalk when exporting gradients from the 437-label volume to the 438-position CIFTI axis. CIFTI position 419 is empty.
- For primary and sensitivity analyses, use separate directories for each cohort, parcellation, and reconstruction. The standalone group stage searches the residual directory for inputs. Use a residual directory containing only the intended cohort and sessions.

Run `python SCGM.py --help` for all options. The following shell example uses the 4 mm endpoint radius for the reconstruction. Set the remaining variables from the study configuration before executing.

```bash
python SCGM.py --stage all \
  --qsirecon-root "$QSI_ROOT" --tractography-root "$TRACT_ROOT" \
  --connectome-root outputs/connectomes --residual-root outputs/residuals \
  --gradient-root outputs/gradients --group-root outputs/group \
  --atlas-name iCSC438 --atlas-tsv "${ATLAS_TSV:?Set path to the iCSC-438 label TSV}" \
  --gradient-template "${CIFTI_TEMPLATE:?Set path to the parcel-scalar template}" \
  --parcel-crosswalk "${PARCEL_CROSSWALK:?Set path to the parcel crosswalk}" \
  --n-template-parcels 438 \
  --missing-parcels 419 --subjects-file "$COHORT_LIST" --sessions 01 02 \
  --assignment-radial-search-mm 4 \
  --alpha 0.5 \
  --top-percent "${TOP_PERCENT:?Set verified edge percentage}" \
  --n-components 50 \
  --output-mode "${OUTPUT_MODE:?Set verified residual mode}"
```

The explicit radius is passed to SIFT2, length, and count connectomes. Omitting it preserves the installed MRtrix behavior. Use fresh output directories when any reconstruction setting changes. An explicit 4 mm radius exactly reproduced the audited historical raw SIFT2 matrix. See `tools/audit_endpoint_radius.py --help` for the comparison procedure.

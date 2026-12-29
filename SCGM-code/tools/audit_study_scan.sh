#!/usr/bin/env bash
# Read-only audit for the original qsirecon152/connectomes152 layout.
set -euo pipefail

if [[ $# -ne 5 ]]; then
    printf '%s\n' "Usage: $0 SUBJECT SESSION QSI_ROOT TRACT_ROOT CONNECTOME_ROOT" >&2
    exit 2
fi

subject="sub-${1#sub-}"
session="ses-${2#ses-}"
qsi_root=$3
tract_root=$4
connectome_root=$5
stem="${subject}_${session}_run-01_space-ACPC"
scan_dir="$subject/$session/dwi"
tool_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

command -v tck2connectome >/dev/null || {
    printf '%s\n' "Load the historical MRtrix module before running the audit." >&2
    exit 2
}

tck2connectome -version
python "$tool_dir/audit_endpoint_radius.py" \
    --tractogram "$tract_root/$scan_dir/${stem}_model-ifod2_streamlines.tck" \
    --parcellation "$qsi_root/$scan_dir/${stem}_seg-iCSC438_dseg.mif.gz" \
    --weights "$tract_root/$scan_dir/${stem}_model-sift2_streamlineweights.csv" \
    --reference "$connectome_root/$scan_dir/connectome_sift2.csv"

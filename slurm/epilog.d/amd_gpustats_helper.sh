#!/bin/bash
# Remove the AMD exporter job files written by the matching prolog helper.
# Only files still owned by this job are removed. Always exits 0.
HELPER="$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/../amd_gpustats.py"
if ! out=$(timeout 10 python3 "$HELPER" epilog 2>&1) || [ -n "$out" ]; then
  logger -t jobstats-amd-gpustats-epilog -- "job=${SLURM_JOB_ID:-unknown}: ${out:-helper failed}; job completion continues"
fi
exit 0

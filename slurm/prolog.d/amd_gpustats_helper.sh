#!/bin/bash
# Label AMD GPU metrics with Slurm job info for the AMD Device Metrics Exporter.
# Replaces AMD's bundled slurm-prolog.sh; see slurm/amd_gpustats.py.
# Slurm must never drain a node because this helper fails, so it always exits 0.
# Requires PrologFlags=Alloc so SLURM_JOB_GPUS is set in the prolog environment.
HELPER="$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/../amd_gpustats.py"
KEY_MODE="${AMD_GPUSTATS_KEY:-render_minor}"
if ! out=$(timeout 10 python3 "$HELPER" prolog --key "$KEY_MODE" 2>&1); then
  logger -t jobstats-amd-gpustats-prolog -- "job=${SLURM_JOB_ID:-unknown}: ${out:-helper failed}; job launch continues"
fi
exit 0

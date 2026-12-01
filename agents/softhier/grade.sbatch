#!/bin/bash -l
# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
#SBATCH -A g34
#SBATCH -J softhier-grade
#SBATCH -t 04:00:00
# Grades folders on GVSoC inside the SoftHier v1 image, in parallel: each line of $LIST is "TASK FOLDER".
#   LIST=jobs.txt sbatch -p amdrtx -c 32 --mem=64G -o grade-%j.out grade.sbatch   # one GVSoC run per core
# With REFERENCE=1 each folder first gets the task's scalar reference kernel.c (the baseline).
set -uo pipefail
HERE=${HERE:-$(pwd)}
IMAGE=${IMAGE:-/scratch/ybudanaz/softhier/image/softhier-v1.sif}
grade() {
  set -- $1
  [ "${REFERENCE:-0}" = 1 ] && singularity exec -B /scratch/ybudanaz "$IMAGE" python3 "$HERE/host.py" reference "$1" "$2"
  singularity exec -B /scratch/ybudanaz "$IMAGE" python3 "$HERE/host.py" grade "$1" "$2"
}
export -f grade; export HERE IMAGE REFERENCE
xargs -a "${LIST:?a file of TASK FOLDER lines}" -P "${SLURM_CPUS_PER_TASK:-8}" -I{} bash -c 'grade "{}"'

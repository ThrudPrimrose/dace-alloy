#!/bin/bash
# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# Runs every program folder of a prepared gate on a Slurm cluster in the SoftHier v1 image, then fetches the logs:
#   gate/slurm.sh <local gate folder> <ssh host> <remote folder> <image.sif> [sbatch option...]
# The remote folder and the image are absolute paths on the cluster. rsync deletes what else the remote folder holds.
# One Slurm job builds and runs the folders in parallel. This script waits for it.
set -euo pipefail
if [ $# -lt 4 ]; then
    sed -n 5p "$0" >&2
    exit 2
fi
LOCAL=$(cd "$1" && pwd)
HOST=$2 REMOTE=$3 IMAGE=$4
shift 4
rsync -a --delete "$LOCAL/" "$HOST:$REMOTE/"
ssh "$HOST" "cat > $REMOTE/run.sbatch" <<SBATCH
#!/bin/bash
#SBATCH -J softhier-gate -N 1 -c 32 --mem=64G -t 1:00:00 --output=$REMOTE/slurm-%j.out
# one folder per allocated core
ls -d $REMOTE/*/ | xargs -P \$SLURM_CPUS_PER_TASK -I{} sh -c \
    '[ ! -f {}build_run.sh ] || singularity exec -B $REMOTE $IMAGE {}build_run.sh > {}build_run.log 2>&1'
SBATCH
JOB=$(ssh "$HOST" "sbatch --parsable $* $REMOTE/run.sbatch")
echo "job $JOB"
while ssh "$HOST" "squeue -h -j $JOB" | grep -q .; do sleep 30; done
rsync -a --include='*/' --include='build_run.log' --include='gvsoc.out' --exclude='*' "$HOST:$REMOTE/" "$LOCAL/"

#!/bin/bash -l
# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# Is ttsim trustworthy as the card's correctness filter (trust.py): the card-graded kernels and their mutants, graded
# twice on v1.9.6 and once on v1.17.1-p063, then the report.
#   sbatch -p <partition> -w <node> -c 128 --mem=0 -t 04:00:00 agents/tensix/ttsim/trust.sh WORK
#SBATCH -J ttsim-trust
#SBATCH -A g34
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# sbatch runs a spool copy: then the job's own script names the folder (not when another job's script calls this one)
[ -f "$HERE/ttsim.sh" ] || [ -z "${SLURM_JOB_ID:-}" ] ||
  HERE=$(dirname "$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')")
[ -x "$HERE/ttsim.sh" ] || { echo "no ttsim.sh in $HERE: nothing graded" >&2; exit 1; }  # a verdict is never a setup error
WORK=$1
python3 "$HERE/trust.py" setup "$HERE/../agents" "$WORK"
for pass in a b p063; do
  version=v1.9.6; [ $pass = p063 ] && version=v1.17.1-p063
  find "$WORK/$pass" -mindepth 2 -maxdepth 2 -type d | sort |
    TTSIM_VERSION=$version xargs -r -P "${PAR:-48}" -I{} sh -c \
      "timeout 1800 '$HERE/ttsim.sh' python '$HERE/grade_one.py' {} > {}.ttsim.log 2>&1 || true"
  echo "$pass ($version): $(ls "$WORK/$pass"/*/*.ttsim | wc -l) verdicts"
done
python3 "$HERE/trust.py" report "$WORK"

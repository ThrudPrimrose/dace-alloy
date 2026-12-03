#!/bin/bash -l
# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# ttsim correctness of every finished Tensix E3 episode of the runs named that has no verdict of this ttsim release
# yet: RUN/submissions/<name>.ttsim (and .ttsim.log). stage_e3.py then sends only the correct ones to the card.
#   sbatch -p amdrtx -w <node> -c 128 --mem=0 -t 04:00:00 agents/tensix/ttsim/grade.sh RUN...
#SBATCH -J e3-ttsim-tensix
#SBATCH -A g34
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# sbatch runs a spool copy: then the job's own script names the folder (not when another job's script calls this one)
[ -f "$HERE/ttsim.sh" ] || [ -z "${SLURM_JOB_ID:-}" ] ||
  HERE=$(dirname "$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')")
[ -x "$HERE/ttsim.sh" ] || { echo "no ttsim.sh in $HERE: nothing graded" >&2; exit 1; }  # a verdict is never a setup error
export HERE TTSIM_VERSION=${TTSIM_VERSION:-v1.9.6}  # ttsim.sh's default
one() {  # one episode; a run that leaves no verdict still gets one, so the sweep never retries it silently
  local sub=$1
  timeout "${TTSIM_TIMEOUT:-3600}" "$HERE/ttsim.sh" python "$HERE/grade_one.py" "$sub" >"$sub.ttsim.log" 2>&1
  local rc=$?
  grep -q "ttsim-bh-$TTSIM_VERSION" "$sub.ttsim" 2>/dev/null ||
    printf '{"name": "%s", "device": "ttsim-bh-%s", "ok": false, "error": "no verdict (exit %s, see .ttsim.log)"}\n' \
      "$(basename "$sub")" "$TTSIM_VERSION" "$rc" >"$sub.ttsim"
  grep -h TTSIM-VERDICT "$sub.ttsim.log" | cut -c1-300
}
export -f one
for run in "$@"; do
  for sub in "$run"/submissions/*/; do
    sub=${sub%/}
    [ -s "$sub/run.json" ] && ! grep -q "ttsim-bh-$TTSIM_VERSION" "$sub.ttsim" 2>/dev/null && echo "$sub"
  done
done | xargs -r -P "${PAR:-24}" -I{} bash -c 'one "$1"' _ {}
for run in "$@"; do
  echo "$run: ok $(grep -l '"ok": true' "$run"/submissions/*.ttsim 2>/dev/null | wc -l) of $(ls "$run"/submissions/*.ttsim 2>/dev/null | wc -l)"
done

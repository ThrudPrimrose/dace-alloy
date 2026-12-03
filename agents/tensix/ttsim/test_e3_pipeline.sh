#!/bin/bash -l
# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# End-to-end test of the Tensix E3 path, with ttsim standing in for the card: an episode run with GOOD episodes and
# one broken copy -> grade.sh (ttsim correctness) -> export.sh + stage_e3.py (the batch a push would carry) -> the
# card workflow's own commands (job.py run / passed / code) on ttsim. Passes when the stock E3 baselines and every
# GOOD episode come out correct, the broken copy is graded wrong and never staged, and the card step agrees with ttsim.
#   sbatch -p amdrtx -w <node> -c 16 --mem=64G -t 04:00:00 agents/tensix/ttsim/test_e3_pipeline.sh GOOD_EPISODE...
#SBATCH -J e3-ttsim-pipeline
#SBATCH -A g34
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# sbatch runs a spool copy: then the job's own script names the folder (not when another job's script calls this one)
[ -f "$HERE/ttsim.sh" ] || [ -z "${SLURM_JOB_ID:-}" ] ||
  HERE=$(dirname "$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')")
[ -x "$HERE/ttsim.sh" ] || { echo "no ttsim.sh in $HERE: nothing graded" >&2; exit 1; }  # a verdict is never a setup error
TENSIX=$(dirname "$HERE")
: "${TTSIM_HOME:=/scratch/$USER/ttsim}" "${TTSIM_VENV:=$TTSIM_HOME/venv063}"
: "${TTSIM_IMAGE:=/scratch/$USER/tensix/image/tt-metalium-v0.63.0.sif}"  # its python 3.10 runs the host-side scripts
export TTSIM_HOME TTSIM_VENV
fail=0
check() { if eval "$2"; then echo "ok: $1"; else echo "FAIL: $1"; fail=1; fi; }
W=$(mktemp -d "$TTSIM_HOME/e2e-XXXXXX")
echo "work folder $W"
mkdir -p "$W/run/submissions" "$W/tree"
for good in "$@"; do
  cp -r "$good" "$W/run/submissions/"
done
first=$(basename "$1")
bad=${first%-r*}-broken-r0  # a copy whose compute kernel cannot build: ttsim must reject it
cp -r "$1" "$W/run/submissions/$bad"
echo '#error "pipeline test: this kernel does not build"' >"$W/run/submissions/$bad/compute.cpp"

# 1. ttsim correctness of the run
PAR=4 bash "$HERE/grade.sh" "$W/run"
for good in "$@"; do
  check "ttsim grades $(basename "$good") correct" "grep -q '\"ok\": true' '$W/run/submissions/$(basename "$good").ttsim'"
done
check "ttsim grades the broken copy wrong" "grep -q '\"ok\": false' '$W/run/submissions/$bad.ttsim'"

# 2. the batch a push would carry
bash "$TENSIX/export.sh" "$W/tree"
singularity exec -B "$TTSIM_HOME:$TTSIM_HOME" -B "$TENSIX:$TENSIX" "$TTSIM_IMAGE" python3 "$TENSIX/stage_e3.py" "$W/tree" 0 "$W/run" |
  tee "$W/staged.txt"
check "the broken copy is not staged" "[ ! -e '$W/tree/agents/submissions/$bad' ]"

# 3. the card workflow's steps (.daisy/agents.yml), on ttsim
ln -s "$TTSIM_VENV" "$W/tree/rows/venv"
"$HERE/ttsim.sh" bash -c "cd $W/tree && AGENT_TIMEOUT=${TTSIM_TIMEOUT:-3600} rows/venv/bin/python agents/job.py run stock reference generated submissions" \
  >"$W/card-run.log" 2>&1
grep -h "AGENT-VERDICT\|PASSED" "$W/card-run.log" | cut -c1-240
# passed and code only read verdicts.json: the image's python, no simulator
job() { (cd "$W/tree" && singularity exec -B "$TTSIM_HOME:$TTSIM_HOME" "$TTSIM_IMAGE" python3 agents/job.py "$@"); }
job passed >"$W/card-passed.log" 2>&1
check "job.py passed exits 0" "[ $? = 0 ]"
for name in stock/e3_gemm stock/e3_dual_gemm stock/e3_attention stock/e3_graupel $(for g in "$@"; do basename "$g"; done); do
  job code "$name" >/dev/null 2>&1
  check "card step: $name correct" "[ $? = 0 ]"
done
[ $fail = 0 ] && echo "PIPELINE OK" || echo "PIPELINE FAILED (logs in $W)"
exit $fail

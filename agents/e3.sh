#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# E3 on a study outside the training data: MODEL's episodes (default oss120b) for every task x configuration (none,
# docs, tool), REPEATS (default 20) each, with the 2.5M-token budget. From an alloy checkout on the laptop or on ault:
#   agents/e3.sh softhier|tensix ENDPOINT [TASKS...]
# ENDPOINT: a vLLM serve job's run folder (holding endpoint.json), or an endpoint .json of a hosted service naming
# its keys by variable ({"url": ..., "model": ..., "key_env": "SWISSAI_RESEARCH_API_KEY*"}). A hosted run must be
# started on ault: the job inherits the keys from the shell that submits it, and no file holds them.
# Without TASKS, softhier runs the four E3 kernels (agents/softhier/e3/tasks.json).
# softhier: each submission is graded and timed on GVSoC in the same job (submissions/<name>.verdict). tensix: files
# only; copy submissions/ into agents/tensix/agents/submissions, export (agents/tensix/export.sh) and push the agents
# branch of alloy-tenstorrent, which grades and times them on the card.
# CONFIGS="none docs tool" and TOKENS=2500000 by default. Ships alloy at HEAD (committed files only), builds its
# environment in the job, and prints the job id and the run folder. The serve job must be running.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
STUDY=${1:?softhier or tensix}; ENDPOINT=${2:?a serve job run folder, or an endpoint .json}; shift 2
[[ $ENDPOINT == *.json ]] || ENDPOINT=$ENDPOINT/endpoint.json
CONFIGS=${CONFIGS:-none docs tool}
TOKENS=${TOKENS:-2500000}
REPEATS=${REPEATS:-20}
MODEL=${MODEL:-oss120b}
JOBS=${JOBS:-32}
RUN=/scratch/ybudanaz/agents/e3-$STUDY/$MODEL-$(date +%Y%m%d-%H%M%S)-$(git -C "$HERE" rev-parse --short HEAD)
# On ault itself the commands run here, so sbatch passes this shell's keys to the job; elsewhere through ssh.
on_ault() { if [[ $(hostname) == ault* ]]; then bash -c "$1"; else ssh ault "$1"; fi; }
on_ault "mkdir -p $RUN"
git -C "$HERE" archive --prefix=alloy/ HEAD | on_ault "tar xf - -C $RUN"
[ $# -eq 0 ] || for task in "$@"; do for config in $CONFIGS; do for rep in $(seq 1 "$REPEATS"); do
  echo "$task $config $rep"; done; done; done | on_ault "cat > $RUN/episodes.txt"  # without TASKS: every task
on_ault "cat > $RUN/job.sh" <<EOF
#!/bin/bash -l
set -uo pipefail
cd $RUN
export UV_CACHE_DIR=/scratch/ybudanaz/.cache/uv
~/.local/bin/uv venv -q --python 3.12 venv && ~/.local/bin/uv pip install -q --python venv/bin/python -e alloy || exit 3
PYTHON=$RUN/venv/bin/python GRADE=1 SOFTHIER_IMAGE=${SOFTHIER_IMAGE:-/scratch/ybudanaz/softhier/image-p/softhier-v1.sif} \\
  TT_DOCS_TREE=/scratch/ybudanaz/.cache/tt-metal-v0.63.0 CONFIGS="$CONFIGS" TOKENS=$TOKENS REPEATS=$REPEATS \\
  MODEL=$MODEL JOBS=$JOBS bash alloy/agents/e3_episodes.sh $STUDY $RUN $ENDPOINT
EOF
on_ault "sbatch --parsable -A g34 -p amdrtx -c 64 --mem=128G -t 1-00:00:00 -J e3-$STUDY-$MODEL -o $RUN/e3.out $RUN/job.sh"
echo "$RUN"

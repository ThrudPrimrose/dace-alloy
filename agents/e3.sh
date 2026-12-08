#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# E3 on a study outside the training data: MODEL's episodes (default oss120b) for every task x configuration (none,
# docs, tool), REPEATS (default 20) each (REPS="3 7" runs only those repeat numbers), with the 2.5M-token budget. From an alloy checkout on the laptop or on ault:
#   agents/e3.sh softhier|tensix|gh200|mi300a|avx512 ENDPOINT [TASKS...]
# ENDPOINT: swissai (the Swiss AI service, agents/endpoints/swissai-$MODEL.json: MODEL oss120b, qwen38, kimik31, glm53flash or
# glm53; swissai-<name>: agents/endpoints/swissai-<name>.json, e.g. a key subset), a vLLM serve job's run folder
# (holding endpoint.json), or an endpoint .json on ault of a hosted service
# naming its keys by variable ({"url": ..., "model": ..., "key_env": "SWISSAI_RESEARCH_API_KEY*"}). The job sources its keys
# from KEYS_FILE (default /scratch/ybudanaz/.e3-keys.env, lines such as export KEY="value"), which must be owned by
# ybudanaz with mode 400 or 600 and no ACL entries, or the job refuses to start; without that file it inherits them
# from the shell that runs sbatch on ault.
# Without TASKS, softhier runs the four E3 kernels (agents/softhier/e3/tasks.json).
# Episodes are blind (frozen E3 protocol, 12-01): the job only generates; nothing runs a kernel while agents work.
# softhier: once every episode is in, GRADE_RUN=<run folder> agents/e3.sh softhier - submits that run's grading job,
# which grades and times each submission on GVSoC (submissions/<name>.verdict). tensix: files only; copy submissions/
# into agents/tensix/agents/submissions, export (agents/tensix/export.sh) and push the agents branch of
# alloy-tenstorrent, which grades and times them on the card.
# CONFIGS="none docs tool" and TOKENS=2500000 by default (softhier also takes docs-score and tool-score: the score tool
# runs the kernel on GVSoC, so those episodes are not blind and go to the study folder e3-softhier-score).
# Ships alloy at HEAD (committed files only), builds its environment in the job, and prints the job id and the run folder. The serve job must be running. RESUME=<run folder>
# submits that run's job again (finished episodes kept). HOLD=1 submits a new run's first job held (scontrol release
# starts it); its resubmissions are not held.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
STUDY=${1:?softhier, tensix, gh200, mi300a or avx512}; ENDPOINT=${2:?a serve job run folder, or an endpoint .json}; shift 2
MODEL=${MODEL:-oss120b}
[[ $ENDPOINT == swissai ]] && ENDPOINT=swissai-$MODEL  # swissai-<name>: agents/endpoints/swissai-<name>.json
[[ $ENDPOINT == *.json || $ENDPOINT == swissai-* ]] || ENDPOINT=$ENDPOINT/endpoint.json
CONFIGS=${CONFIGS:-none docs tool}
TOKENS=${TOKENS:-2500000}
REPEATS=${REPEATS:-20}
KEYS_FILE=${KEYS_FILE:-/scratch/ybudanaz/.e3-keys.env}
# The service admits 10 parallel requests per key (HTTP 429 max_parallel_requests, 12-01) and episode i uses key
# i mod the number of keys (every SWISSAI_RESEARCH_API_KEY* line of KEYS_FILE; 5 since 12-03): 20 episodes at once
# leave room for two runs on the same keys.
JOBS=${JOBS:-20}
[[ $ENDPOINT != swissai-* ]] || [ -f "$HERE/agents/endpoints/$ENDPOINT.json" ] || { echo "no agents/endpoints/$ENDPOINT.json"; exit 2; }
# ault's amdrtx limit is one day: the job stops its episodes 30 min before and submits itself again while it made
# progress or waited on the service, so a throttled service (HTTP 429, waited out without limit) delays the run
# but never ends it.
# NODES: extra sbatch node flags (e.g. "-x ault41,ault43", or "-p amda100 -t 4:00:00 -w ault25"), kept by every
# resubmission. AGENT_TIMEOUT ends the episodes before the job's limit so the job can submit itself again: 23.5h
# for the default one-day limit, about 3.5h on a 4-hour partition.
AGENT_TIMEOUT=${AGENT_TIMEOUT:-23.5h}
SBATCH="sbatch --parsable -A g34 -p amdrtx -t 1-00:00:00 -J e3-$STUDY-$MODEL ${NODES:-}"
# feedback configurations (docs-score, tool-score) get their own study folder, never mixed with blind runs
SCORED=$(case " $CONFIGS " in *-score\ *) echo -score;; esac)
# Agent jobs only wait on the service and compile (build_check): 8 cores, 15G fit beside other jobs; grading
# simulates one episode per core. Feedback configurations run GVSoC inside the episode: 32 cores, 64G.
SIZE="-c 8 --mem=15G"; [[ -z $SCORED ]] || SIZE="-c 32 --mem=64G"
AGENT_SBATCH="$SBATCH $SIZE"; GRADE_SBATCH="$SBATCH -c 64 --mem=128G"
# On ault itself the commands run here, so sbatch passes this shell's keys to the job; elsewhere through ssh.
on_ault() { if [[ $(hostname) == ault* ]]; then bash -c "$1"; else ssh ault "$1"; fi; }
if [[ -n ${GRADE_RUN:-} ]]; then  # GRADE_RUN=<run folder>: its grading job, after every episode is in
  on_ault "$GRADE_SBATCH -o $GRADE_RUN/grade-%j.out $GRADE_RUN/grade.sh"
  echo "$GRADE_RUN"
  exit
fi
if [[ -n ${RESUME:-} ]]; then  # RESUME=<run folder>: submit its job again, keeping every finished episode
  on_ault "$AGENT_SBATCH -o $RESUME/e3-%j.out $RESUME/job.sh"
  echo "$RESUME"
  exit
fi
# v2 (12-04): runs start afresh under agents-v2; the v1 runs stay in /scratch/ybudanaz/agents/e3-*, kept, not used
RUN=/scratch/ybudanaz/agents-v2/e3-$STUDY$SCORED/$MODEL-$(date +%Y%m%d-%H%M%S)-$(git -C "$HERE" rev-parse --short HEAD)
on_ault "mkdir -p $RUN"
[[ $ENDPOINT != swissai-* ]] || ENDPOINT=$RUN/alloy/agents/endpoints/$ENDPOINT.json
git -C "$HERE" archive --prefix=alloy/ HEAD | on_ault "tar xf - -C $RUN"
[ $# -eq 0 ] || for task in "$@"; do for config in $CONFIGS; do for rep in ${REPS:-$(seq 1 "$REPEATS")}; do
  echo "$task $config $rep"; done; done; done | on_ault "cat > $RUN/episodes.txt"  # without TASKS: every task
on_ault "cat > $RUN/job.sh" <<EOF
#!/bin/bash -l
set -uo pipefail
cd $RUN
export UV_CACHE_DIR=/scratch/ybudanaz/.cache/uv
# The keys: an owner-only file (mode 400 or 600, no ACL entries: ls marks those with +), read without echo; a file
# anyone else can read is refused.
if [ -e $KEYS_FILE ]; then
  case "\$(stat -c %a:%U $KEYS_FILE):\$(ls -ld $KEYS_FILE | cut -c11)" in
    400:ybudanaz:[!+]|600:ybudanaz:[!+]) ;;
    *) echo "$KEYS_FILE: must be mode 400 or 600, owned by ybudanaz, without ACL entries"; exit 4 ;;
  esac
  set -a; . $KEYS_FILE; set +a
fi
# PyPI answers directly but not through the proxy: the venv comes first (2026-12-01)
[ -x venv/bin/python ] || { ~/.local/bin/uv venv -q --python 3.12 venv && ~/.local/bin/uv pip install -q --python venv/bin/python -e alloy; } || exit 3
# ault reaches the hosted endpoint only through ETH's proxy (direct TCP 443 to it times out, 2026-12-01)
export https_proxy=http://proxy.ethz.ch:3128
done_files() { find submissions -maxdepth 2 \( -name run.json -o -name '*.verdict' \) 2>/dev/null | wc -l; }
before=\$(done_files); touch .job-start
PYTHON=$RUN/venv/bin/python GRADE=0 SOFTHIER_IMAGE=${SOFTHIER_IMAGE:-/scratch/ybudanaz/softhier/image-p5/softhier-v1.sif} \\
  TENSIX_IMAGE=${TENSIX_IMAGE:-/scratch/ybudanaz/tensix/image/tt-metalium-v0.63.0.sif} \\
  NVIDIA_IMAGE=${NVIDIA_IMAGE:-/scratch/ybudanaz/ce-images/hpcagent_bench-judge-nvidia-x86_64-latest.sif} \\
  ROCM_IMAGE=${ROCM_IMAGE:-/scratch/ybudanaz/rocm72/rocm72.sif} ${TT_DOCS_TREE:+TT_DOCS_TREE="$TT_DOCS_TREE"} CONFIGS="$CONFIGS" TOKENS=$TOKENS REPEATS=$REPEATS \\
  MODEL=$MODEL JOBS=$JOBS timeout $AGENT_TIMEOUT bash alloy/agents/e3_episodes.sh $STUDY $RUN $ENDPOINT
left=0; while read -r task config rep; do [ -s submissions/\$task-$MODEL-\$config-r\${rep:-1}/run.json ] || left=\$((left + 1)); done < episodes.txt
waited=\$(find submissions -name '*.log' -newer .job-start -exec grep -l '^retry:' {} + | wc -l)
echo "episodes left: \$left, finished or graded this job: \$((\$(done_files) - before)), episodes that waited on the service: \$waited"
# Again while episodes are left and the job finished one or only waited on the service; a job that did neither crashed.
(( left == 0 || (\$(done_files) == before && waited == 0) )) || $AGENT_SBATCH -o $RUN/e3-%j.out $RUN/job.sh
EOF
# The grading job: no keys, no service; every finished episode's kernel.c on GVSoC, one per core. A rerun grades only
# what is still ungraded.
on_ault "cat > $RUN/grade.sh" <<EOF
#!/bin/bash -l
set -uo pipefail
cd $RUN
left=0; while read -r task config rep; do [ -s submissions/\$task-$MODEL-\$config-r\${rep:-1}/run.json ] || left=\$((left + 1)); done < episodes.txt
echo "episodes not finished (left ungraded): \$left"
PYTHON=$RUN/venv/bin/python GRADE=only SOFTHIER_IMAGE=${SOFTHIER_IMAGE:-/scratch/ybudanaz/softhier/image-p5/softhier-v1.sif} \\
  NVIDIA_IMAGE=${NVIDIA_IMAGE:-/scratch/ybudanaz/ce-images/hpcagent_bench-judge-nvidia-x86_64-latest.sif} \\
  ROCM_IMAGE=${ROCM_IMAGE:-/scratch/ybudanaz/rocm72/rocm72.sif} \\
  MODEL=$MODEL JOBS=\${GRADE_JOBS:-\${SLURM_CPUS_PER_TASK:-64}} bash alloy/agents/e3_episodes.sh $STUDY $RUN none
echo "graded: \$(ls submissions/*.verdict 2>/dev/null | wc -l)"
EOF
on_ault "$AGENT_SBATCH ${HOLD:+--hold} -o $RUN/e3-%j.out $RUN/job.sh"  # HOLD=1: held until scontrol release
echo "$RUN"

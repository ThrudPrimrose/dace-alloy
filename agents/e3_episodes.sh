#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later
# The E3 episodes of one study inside an allocation, called by the ault launcher (agents/e3.sh):
#   agents/e3_episodes.sh softhier|tensix|gh200|mi300a|avx512 RUN ENDPOINT_JSON
# RUN/episodes.txt lists "<task> <config> [rep]" lines; without it every task of the study (softhier: the four E3 kernels of softhier/e3/tasks.json; tensix: the four E3 kernels of tensix/agents/e3/tasks.json) runs under each
# of CONFIGS (default "none docs tool") across REPEATS (default 20, the E3 design: 20 independent episodes per kernel) repetitions. Each episode: run_agent.py with TOKENS
# (default 2500000) into RUN/submissions/<task>-<model>-<config>-r<rep>. A rerun on the same RUN skips finished episodes
# (run.json, and the verdict when grading) and restarts the cut-short ones. GRADE=1 also grades a SoftHier submission on
# GVSoC in SOFTHIER_IMAGE (singularity); GRADE=0 leaves grading for later; GRADE=only grades finished episodes and
# runs no agent (e3.sh's grading job, after every episode is in). PYTHON is the interpreter with alloy
# installed; JOBS episodes run at once (default SLURM_CPUS_PER_TASK, else 16). Tensix needs TT_DOCS_TREE (the pinned
# tt-metal docs tree).
set -euo pipefail
ALLOY=$(cd "$(dirname "$0")/.." && pwd)
STUDY=${1:?softhier, tensix, gh200, mi300a or avx512}; RUN=${2:?run folder}; ENDPOINT=${3:?endpoint.json}
PYTHON=${PYTHON:-python3}
CONFIGS=${CONFIGS:-none docs tool}
REPEATS=${REPEATS:-20}
TOKENS=${TOKENS:-2500000}
GRADE=${GRADE:-0}
JOBS=${JOBS:-${SLURM_CPUS_PER_TASK:-16}}
MODEL=${MODEL:-oss120b}
mkdir -p "$RUN/submissions"
cd "$RUN"
if [ ! -s episodes.txt ]; then
  tasks=$("$PYTHON" -c "import json,sys; print(' '.join(t['name'] for t in json.load(open(sys.argv[1]))))" \
    "$ALLOY/agents/$(case $STUDY in tensix) echo tensix/agents/e3;; softhier) echo softhier/e3;; *) echo "$STUDY";; esac)/tasks.json")
  for task in $tasks; do
    for config in $CONFIGS; do
      for rep in $(seq 1 "$REPEATS"); do
        echo "$task $config $rep"
      done
    done
  done > episodes.txt
fi
export ALLOY_REPO=$ALLOY
# docs: the bench's docs-md pages of the accelerator targets
declare -A ACCEL_DOCS=([gh200]=sm90 [mi300a]=gfx942 [avx512]=x86)
if [ -n "${ACCEL_DOCS[$STUDY]:-}" ]; then
  mkdir -p docs && cp -r "$ALLOY"/alloy/hb_plugin/skills/docs-md-"${ACCEL_DOCS[$STUDY]}"-* docs/ && export DOCS_TREE=$RUN/docs
elif [ "$STUDY" = softhier ]; then  # docs: the bench's docs-md-softhier pages
  mkdir -p docs && cp -r "$ALLOY"/alloy/hb_plugin/skills/docs-md-softhier-* docs/ && export DOCS_TREE=$RUN/docs
  # docs-facts: the same pages plus the Alloy catalog page of the target
  mkdir -p docs-facts/alloy && cp -r docs/. docs-facts/ \
    && "$PYTHON" "$ALLOY/agents/tools/facts.py" softhier > docs-facts/alloy/FACTS.md && export FACTS_TREE=$RUN/docs-facts
elif [ -n "${TT_DOCS_TREE:-}" ]; then  # explicit legacy raw tt-metal tree override
  export TT_DOCS_TREE
  "$PYTHON" "$ALLOY/agents/tools/helptool.py" docs fetch
else  # docs: section-indexed docs-md-tensix pages matching the frozen E3 protocol
  mkdir -p docs && cp -r "$ALLOY"/alloy/hb_plugin/skills/docs-md-tensix-* "$ALLOY"/alloy/hb_plugin/skills/tt-metal-* docs/ \
    && export DOCS_TREE=$RUN/docs
fi
episode() {
  # "<slot> <task> <config> [rep]": the slot picks the episode's key (KEY_SLOT modulo the endpoint's keys).
  set -- $1
  export KEY_SLOT=$1; shift
  local rep=${3:-1}
  local out=$RUN/submissions/$1-$MODEL-$2-r$rep
  # A finished episode (run.json written) is kept and only graded if ungraded; one cut short starts from scratch, its
  # folder and log kept in RUN/superseded (tokens it spent, the cause of the cut) and out of the analysis.
  if [ "$GRADE" != only ] && [ ! -s "$out/run.json" ]; then
    if [ -e "$out" ] || [ -e "$out.log" ]; then
      local old=$RUN/superseded/$(basename "$out")-$(date +%Y%m%d-%H%M%S)
      mkdir -p "$old"
      [ ! -e "$out" ] || mv "$out" "$old/episode"
      [ ! -e "$out.log" ] || mv "$out.log" "$old/episode.log"
    fi
    rm -f "$out.verdict"
    "$PYTHON" "$ALLOY/agents/run_agent.py" "$1" "$2" "$out" --study "$STUDY" --endpoint "$ENDPOINT" --tokens "$TOKENS" \
      > "$out.log" 2>&1 || true
  fi
  # Only a finished episode is graded: a verdict of a crashed one would count as progress and resubmit e3.sh's job forever.
  if [ "$GRADE" != 0 ] && [ -s "$out/run.json" ] && [ ! -s "$out.verdict" ]; then
    if [ "$STUDY" = softhier ]; then
      rm -f "$out/verdict.json"  # runs before 12-01 gave agents a `run` tool that left one: only this grade's counts
      singularity exec -B "$RUN" -B /scratch/ybudanaz "$SOFTHIER_IMAGE" python3 "$ALLOY/agents/softhier/host.py" grade \
        "$1" "$out" > "$out.verdict.part" 2>&1 || true
      # Move only when host.py wrote verdict.json so a killed/OOM container is retried rather than marked graded.
      [ -s "$out/verdict.json" ] && mv "$out.verdict.part" "$out.verdict"
    elif [ "$STUDY" = gh200 ] || [ "$STUDY" = mi300a ] || [ "$STUDY" = avx512 ]; then
      rm -f "$out/verdict.json"
      if [ "${GRADE_NATIVE:-0}" = 1 ]; then
        "$PYTHON" "$ALLOY/agents/accel/host.py" grade "$STUDY" "$1" "$out" > "$out.verdict.part" 2>&1 || true
      else
        local img="$NVIDIA_IMAGE"
        local gpu_flag="--nv"
        if [ "$STUDY" = mi300a ]; then
          img="$ROCM_IMAGE"
          gpu_flag="--rocm"
        elif [ "$STUDY" = avx512 ]; then
          gpu_flag=""
        fi
        singularity exec $gpu_flag -B "$RUN" -B "$ALLOY" -B /scratch/ybudanaz "$img" \
          python3 "$ALLOY/agents/accel/host.py" grade "$STUDY" "$1" "$out" > "$out.verdict.part" 2>&1 || true
      fi
      [ -s "$out/verdict.json" ] && mv "$out.verdict.part" "$out.verdict"
    fi
  fi
}
export -f episode; export RUN STUDY ENDPOINT PYTHON TOKENS GRADE GRADE_NATIVE="${GRADE_NATIVE:-0}" MODEL ALLOY SOFTHIER_IMAGE="${SOFTHIER_IMAGE:-}" TENSIX_IMAGE="${TENSIX_IMAGE:-}" TT_METAL_HOME="${TT_METAL_HOME:-}" TT_RISCV_CXX="${TT_RISCV_CXX:-}" NVIDIA_IMAGE="${NVIDIA_IMAGE:-}" ROCM_IMAGE="${ROCM_IMAGE:-}"
awk '{print NR - 1, $0}' episodes.txt | xargs -P "$JOBS" -I{} bash -c 'episode "{}"'

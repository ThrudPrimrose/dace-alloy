#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# Grades a skill page on its cases: evals/run.sh SKILL [options of claude plugin eval]
# The skill and its cases are copied to a scratch folder, so the repository's skill page never holds the answers.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
SKILL=${1:?usage: evals/run.sh SKILL [options of claude plugin eval]}
shift
if [ -d "$REPO/evals/$SKILL" ]; then
    page=$REPO/alloy/hb_plugin/skills/$SKILL cases=$REPO/evals/$SKILL
elif [ -d "$REPO/skills/$SKILL/evals" ]; then
    page=$REPO/skills/$SKILL cases=$REPO/skills/$SKILL/evals
else
    echo "no cases for the skill $SKILL in evals/ or skills/" >&2
    exit 2
fi
[ -f "$page/SKILL.md" ] || { echo "$page has no SKILL.md" >&2; exit 2; }
folder=$(mktemp -d "${TMPDIR:-/tmp}/alloy-eval-XXXXXX")/$SKILL
mkdir "$folder"
cp -R "$page/." "$folder"
rm -rf "$folder/evals"
cp -R "$cases" "$folder/evals"
echo "results: $folder/evals/results"
# --scaffold runs the cases' own place-files.sh, --trust-plugin skips the first-run question: both are this repository's
claude plugin eval "$folder" --scaffold --trust-plugin --no-publish "$@"

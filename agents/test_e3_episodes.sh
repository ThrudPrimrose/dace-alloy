#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# Self-check of e3_episodes.sh's grading job (GRADE=only), with a stub singularity and agent (bash
# agents/test_e3_episodes.sh): it starts no agent; a grade that dies is retried later, even when the folder holds an
# older verdict.json; one that finishes is kept.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/bin" "$tmp/run/submissions/e3_gemm-m-none-r1"
out=$tmp/run/submissions/e3_gemm-m-none-r1
printf 'e3_gemm none 1\ne3_gemm docs 1\n' > "$tmp/run/episodes.txt"  # the docs episode is unfinished
printf '#!/bin/sh\ntouch "%s/agent-ran"\n' "$tmp" > "$tmp/bin/agent"
chmod +x "$tmp/bin/agent"
echo '{}' > "$out/run.json"
episodes() { PATH=$tmp/bin:$PATH GRADE=only PYTHON=$tmp/bin/agent MODEL=m JOBS=1 SOFTHIER_IMAGE=stub bash "$HERE/e3_episodes.sh" softhier "$tmp/run" none.json || true; }

# A pre-existing verdict.json must not prevent retry when the grading container is killed before writing a new one.
echo '{"ok": true}' > "$out/verdict.json"
printf '#!/bin/sh\nexit 137\n' > "$tmp/bin/singularity"
chmod +x "$tmp/bin/singularity"
episodes
[ ! -e "$out.verdict" ] || { echo "a killed grade was counted as graded"; exit 1; }
[ ! -e "$tmp/agent-ran" ] || { echo "the grading job started an agent"; exit 1; }

# The grade finishes: host.py writes FOLDER/verdict.json (the last argument) and prints it.
printf '#!/bin/sh\nfor a; do last=$a; done\necho "{\\"ok\\": false}" > "$last/verdict.json"\necho "{\\"ok\\": false}"\n' \
  > "$tmp/bin/singularity"
episodes
grep -q '"ok": false' "$out.verdict" || { echo "a finished grade was not kept"; exit 1; }
echo ok

#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# Self-check of e3_episodes.sh's final grade, with a stub singularity (bash agents/test_e3_episodes.sh): a grade that
# dies is retried later, even when the agent's own `run` calls left a verdict.json in the folder; one that finishes
# is kept.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/bin" "$tmp/run/submissions/e3_gemm-m-none-r1"
out=$tmp/run/submissions/e3_gemm-m-none-r1
echo "e3_gemm none 1" > "$tmp/run/episodes.txt"
echo '{}' > "$out/run.json"
episodes() { PATH=$tmp/bin:$PATH GRADE=1 MODEL=m JOBS=1 SOFTHIER_IMAGE=stub bash "$HERE/e3_episodes.sh" softhier "$tmp/run" none.json || true; }

# The agent's last `run` passed; the final grade's container is then killed before it writes a verdict.
echo '{"ok": true}' > "$out/verdict.json"
printf '#!/bin/sh\nexit 137\n' > "$tmp/bin/singularity"
chmod +x "$tmp/bin/singularity"
episodes
[ ! -e "$out.verdict" ] || { echo "a killed grade was counted as graded"; exit 1; }

# The grade finishes: host.py writes FOLDER/verdict.json (the last argument) and prints it.
printf '#!/bin/sh\nfor a; do last=$a; done\necho "{\\"ok\\": false}" > "$last/verdict.json"\necho "{\\"ok\\": false}"\n' \
  > "$tmp/bin/singularity"
episodes
grep -q '"ok": false' "$out.verdict" || { echo "a finished grade was not kept"; exit 1; }
echo ok

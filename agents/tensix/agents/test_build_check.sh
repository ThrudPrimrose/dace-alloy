#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# Self-check of build_check.py in the tt-metal v0.63.0 release image against the card's own JIT build (pilot
# verdicts in alloy-artifacts/experiments/pilots/blackhole): kernels the card built pass, kernels its build rejected
# fail. Run on a node with singularity, never one running other jobs of ours (its end kills them):
#   TENSIX_IMAGE=/scratch/ybudanaz/tensix/image/tt-metalium-v0.63.0.sif bash agents/tensix/agents/test_build_check.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
IMAGE=${TENSIX_IMAGE:?the tt-metal v0.63.0 release image}
check() { singularity exec -B "$HERE" "$IMAGE" python3 "$HERE/build_check.py" check x "$HERE/$1" 2>&1; }
cd "$HERE"
fail=0
# Built on the card (verdict ok or a numerical error); transc_log_wide-sonnet-none was once rejected by include rules.
for k in reference/* probes/* submissions/{fuse_diamond-sonnet-lookup,matmul-haiku-lookup,transc_log_wide-sonnet-none,tsvc_2_s451-sonnet-none}; do
  [ "$(check "$k")" = "build ok" ] || { echo "the card built $k, build_check rejects it"; fail=1; }
done
# Rejected by the card's build, with the error the agent must see.
while IFS='|' read -r k want; do
  got=$(check "$k" || true)
  [[ $got == *"$want"* ]] || { echo "$k: want '$want', got: ${got:0:300}"; fail=1; }
done <<'EOF'
submissions/matmul-sonnet-none|too few arguments to function
submissions/tsvc_2_s451-haiku-lookup|'init_sfpu' was not declared
submissions/matmul-haiku-none|tensor_accessor.h: No such file
submissions/transc_log_wide-sonnet-none-v2|has not been declared
EOF
[ $fail = 0 ] && echo ok
exit $fail

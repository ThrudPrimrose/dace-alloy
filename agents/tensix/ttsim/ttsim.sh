#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# The card's software (tt-metal v0.63.0 image, ttnn 0.63.0 wheel) on ttsim, for correctness only (ttsim is functional,
# not cycle accurate). Each call gets its own /tmp and simulator folder, so parallel calls never share a device.
#   ttsim.sh venv                       # once: $TTSIM_VENV with torch (CPU) and ttnn==0.63.0
#   ttsim.sh python grade_one.py FOLDER # any command, inside the image on the simulator
# TTSIM_VERSION: the newest ttsim release that runs tt-metal 0.63 (bisected 12-03): v1.3.0-v1.9.6 do through the shim
# (the BAR path from v1.6.1). Later releases refuse what 0.63's firmware and LLK set: DBG_FEATURE_DISABLE bit 11
# (v1.9.7+), config register 29 (v1.10.12+), the legacy ZEROACC mode (v1.16.0+); v1.0-v1.2 lack ZEROACC
# clear_zero_flags. v1.17.1-p063 is v1.17.1 built from source with ttsim063.patch, which restores v1.9.6's handling of
# those three. TTSIM_HOME holds the downloads, builds and the venv (default /scratch/$USER/ttsim); TTSIM_IMAGE the
# v0.63.0 image.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
: "${TTSIM_HOME:=/scratch/$USER/ttsim}" "${TTSIM_VERSION:=v1.9.6}"
: "${TTSIM_IMAGE:=/scratch/$USER/tensix/image/tt-metalium-v0.63.0.sif}" "${TTSIM_VENV:=$TTSIM_HOME/venv063}"
export TTSIM_VERSION TTSIM_VENV
# ttsim v1.6.1+ refuses the tile calls on Blackhole: the shim then goes through the PCIe BAR (TLB windows).
release=${TTSIM_VERSION%-p063}; minor=${release#v1.}; minor=${minor%%.*}; patch=${release##*.}
export TTSIM_SHIM_BAR=$(( minor > 6 || (minor == 6 && patch >= 1) )) TTSIM_SHIM_PCI_CMD=$(( minor >= 10 ))  # v1.10+: PCI command register
bind=(-B "$TTSIM_HOME:$TTSIM_HOME" -B "$HERE/..:$HERE/..")
[[ $HERE/.. == /scratch/* ]] && bind=(-B /scratch/$USER:/scratch/$USER)
if [ "${1:-}" = venv ]; then
  singularity exec "${bind[@]}" "$TTSIM_IMAGE" bash -c "python3 -m venv $TTSIM_VENV && \
    $TTSIM_VENV/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu && \
    $TTSIM_VENV/bin/pip install -q ttnn==0.63.0"
  exec "$0" patch
fi
if [ "${1:-}" = patch ]; then  # this venv only runs on ttsim: never ship it to the card
  # ttsim does not model SFPLOADMACRO and tt-metal 0.63 has no switch for it (TT_METAL_DISABLE_SFPLOADMACRO came
  # later): exp's fast-approximation path (softmax, exp_tile<true>) takes the plain approximation path instead.
  # shortcut: ttsim's exp is then at least as accurate as the card's, so a kernel may pass here and fail there (the
  # card catches it); never the reverse.
  exp_h=$(ls "$TTSIM_VENV"/lib/python3*/site-packages/ttnn/tt_metal/third_party/tt_llk/tt_llk_blackhole/common/inc/sfpu/ckernel_sfpu_exp.h)
  sed -i 's/if constexpr (FAST_APPROX \&\& APPROXIMATION_MODE)/if constexpr (false \&\& FAST_APPROX \&\& APPROXIMATION_MODE)  \/\/ ttsim.sh patch/' "$exp_h"
  echo "patched $(grep -c 'ttsim.sh patch' "$exp_h") branches of $exp_h"
  exit
fi
lib=$TTSIM_HOME/sims/$TTSIM_VERSION/libttsim.so
mkdir -p "$(dirname "$lib")"
(
  flock 9  # parallel calls fetch or build once
  [ -s "$lib" ] && exit
  if [[ $TTSIM_VERSION == *-p063 ]]; then  # release source + ttsim063.patch, built in the image (its glibc)
    src=$(dirname "$lib")/src; rm -rf "$src"; mkdir -p "$src"
    curl -fsSL -o "$src.tgz" "https://github.com/tenstorrent/ttsim/archive/refs/tags/$release.tar.gz"
    echo "eabb4cdee2c5dea9eea49ccbe0b094375eb5a00a678a6a2f4f47c12c61456bf5  $src.tgz" | sha256sum -c >&2  # v1.17.1
    tar xzf "$src.tgz" -C "$src" --strip-components=1
    patch -d "$src" -p1 <"$HERE/ttsim063.patch"
    singularity exec -B "$src:$src" --pwd "$src" "$TTSIM_IMAGE" python3 make.py -j 8 src/_out/bh/libttsim.so >&2
    cp "$src/src/_out/bh/libttsim.so" "$lib"
  else
    curl -fsSL -o "$lib" "https://github.com/tenstorrent/ttsim/releases/download/$TTSIM_VERSION/libttsim_bh.so"
  fi
) 9>"$lib.lock"
mkdir -p "$TTSIM_HOME/priv"
priv=$(mktemp -d "$TTSIM_HOME/priv/XXXXXX")
trap 'rm -rf "$priv"' EXIT
mkdir -p "$priv/tmp" "$priv/sim"
cp "$lib" "$priv/sim/real.so"
singularity exec "${bind[@]}" "$TTSIM_IMAGE" gcc -O2 -shared -fPIC -Wl,-Bsymbolic -o "$priv/sim/libttsim.so" "$HERE/ttsim063_shim.c" -ldl
singularity exec "${bind[@]}" -B "$priv/sim:/sim" -B "$priv/tmp:/tmp" --env "TT_METAL_CACHE=$priv/cache" \
  "$TTSIM_IMAGE" bash "$HERE/in_image.sh" "$@"

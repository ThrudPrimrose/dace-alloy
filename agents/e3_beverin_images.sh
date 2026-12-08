#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# Once, from the laptop, before agents/e3_beverin.sh: copy the four images ault's E3 runs build_check in to beverin,
# bit for bit, so a beverin episode's build_check uses the same compilers as an ault one. Each .sif's squashfs
# partition streams ault -> laptop -> beverin (nothing written on ault or the laptop) as <name>.sqsh, and a Container
# Engine EDF <name>.toml names it with the image's own environment (singularity keeps it in the .sif, the CE does
# not read it). Also makes the serve key (mode 600, no ACL), which only our own server and agents read.
#   agents/e3_beverin_images.sh            # every image missing on beverin
# ~29 GB in all, the CUDA judge image 25 GB of it.
set -euo pipefail
ROOT=/capstor/scratch/cscs/ybudanaz/x86_64/alloy-e3
IMAGES=$ROOT/images
declare -A SIF=(
  [softhier-v1]=/scratch/ybudanaz/softhier/image-p5/softhier-v1.sif
  [tt-metalium-v0.63.0]=/scratch/ybudanaz/tensix/image/tt-metalium-v0.63.0.sif
  [judge-nvidia-x86_64]=/scratch/ybudanaz/ce-images/hpcagent_bench-judge-nvidia-x86_64-latest.sif
  [rocm72]=/scratch/ybudanaz/rocm72/rocm72.sif
)
# A build_check container sees only its own study folders (the run's alloy tree and submissions): not the serve key
# in ROOT/.key, not the rest of /capstor or /iopsstor, so never mount ROOT itself. e3_beverin.sh writes runs under
# ROOT-v2, and the feedback configurations (-score) under their own study folder, so each needs its mount or host.py
# is missing in the episode. One image's studies only: beverin's pyxis rejects an EDF over ~4 KB (12-06).
declare -A STUDIES=(
  [softhier-v1]="softhier softhier-score"
  [tt-metalium-v0.63.0]=tensix
  [judge-nvidia-x86_64]=gh200
  [rocm72]=mi300a
)
mounts() { for study in $1; do printf '%s ' "$ROOT/e3-$study" "$ROOT-v2/e3-$study"; done; }
ALL_MOUNTS=$(for name in "${!STUDIES[@]}"; do mounts "${STUDIES[$name]}"; done)
ssh beverin "mkdir -p $IMAGES $ROOT/.key $ALL_MOUNTS && chmod 700 $ROOT/.key && setfacl -b -k $ROOT/.key
  [ -s $ROOT/.key/e3-serve.key ] || (umask 077; openssl rand -hex 32 > $ROOT/.key/e3-serve.key)"
EDF=$(mktemp)
trap 'rm -f "$EDF"' EXIT
for name in "${!SIF[@]}"; do
  sif=${SIF[$name]}
  if ! ssh beverin "test -s $IMAGES/$name.sqsh"; then
    part=$(ssh ault "singularity sif list $sif" | awk '/Squashfs/ {print $1}')
    ssh ault "singularity sif dump $part $sif" | ssh beverin "cat > $IMAGES/$name.sqsh.part && mv $IMAGES/$name.sqsh.part $IMAGES/$name.sqsh"
  fi
  # The image's environment as singularity starts it, less what the host or the launch sets.
  ssh ault "singularity exec --cleanenv $sif env -0" | python3 -c '
import json, sys
host = {"HOME", "HOSTNAME", "PWD", "OLDPWD", "SHLVL", "_", "USER", "LOGNAME", "TERM", "LANG", "PS1", "PROMPT_COMMAND"}
env = dict(kv.split("=", 1) for kv in sys.stdin.read().split("\0") if "=" in kv)
# Informational *_VERSION labels only bloat the EDF past pyxis' ~4 KB limit, CUDA's two are read by tools.
keep = {k: v for k, v in env.items() if k not in host and not k.startswith(("SINGULARITY", "APPTAINER"))
        and (not k.endswith("_VERSION") or k in ("CUDA_VERSION", "CUDA_DRIVER_VERSION"))}
print(f"# Copyright 2026 ETH Zurich and the Alloy authors. ault {sys.argv[2]}, by agents/e3_beverin_images.sh")
print(f"image = \"{sys.argv[1]}\"")
print("mounts = [" + ", ".join(f"\"{d}:{d}\"" for d in sys.argv[3:]) + "]")
print("writable = true")
print("[env]")
for k, v in sorted(keep.items()):
    print(f"{k} = {json.dumps(v)}")
' "$IMAGES/$name.sqsh" "$sif" $(mounts "${STUDIES[$name]}") > "$EDF"
  # pyxis on beverin fails "failed to parse environment definition file" from 4070 B on (4037 B passes).
  size=$(wc -c < "$EDF")
  (( size <= 4000 )) || { echo "$name.toml is $size B, over beverin's ~4 KB EDF limit" >&2; exit 1; }
  ssh beverin "cat > $IMAGES/$name.toml" < "$EDF"
  echo "$name: $IMAGES/$name.sqsh, $IMAGES/$name.toml"
done

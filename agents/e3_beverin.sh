#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# E3 on beverin with the model served on our own MI300A node: no hosted service, no API key of any provider. One
# job per model and study holds one mi300 node (4x MI300A): a step serves the model on the node's loopback, the
# agents run beside it, and each build_check runs as a Container Engine step in the same image ault uses
# (agents/e3_beverin_images.sh copies them over). From an alloy checkout on the laptop:
#   agents/e3_beverin.sh softhier|tensix|mi300a|gh200|avx512 oss120b|qwen38 [TASKS...]
# Same protocol as agents/e3.sh: blind episodes (the job only generates; grading runs elsewhere after every episode
# is in), CONFIGS="none docs tool", REPEATS=20, TOKENS=2500000, the alloy HEAD it ships. JOBS episodes at once
# (default 32: the local server admits 128 sequences, so JOBS is wall-clock only, never a protocol variable).
# SUBMIT=0 stages the run folder and prints the sbatch line without submitting. RESUME=<run folder> submits that
# run's job again (finished episodes kept). The job stops its episodes 1 h before beverin's one-day limit and
# submits itself again while episodes are left and it finished one.
# Serving (the bench's MI300A lines, bench experiments/experiments.toml [model.oss120b] and
# [experiment.llrbase-c.models.qwen38], docs/serving/oss120b.md and qwen38.md):
#   oss120b  openai/gpt-oss-120b  vLLM   EDF hpcagent-bench-vllm-mi300-latest    tp4, 131072 context
#   qwen38   Qwen/Qwen3.8-27B     SGLang EDF hpcagent-bench-sglang-mi300-latest  tp4, 262144 context, BF16 weights
# The server binds 127.0.0.1 only and checks the key in KEY_FILE (ours, mode 600, no ACL: e3_beverin_images.sh makes it).
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
STUDY=${1:?softhier, tensix, mi300a, gh200 or avx512}; MODEL=${2:?oss120b or qwen38}; shift 2
case $MODEL in
  oss120b) CHECKPOINT=openai/gpt-oss-120b ;;
  qwen38) CHECKPOINT=Qwen/Qwen3.8-27B ;;
  *) echo "MODEL must be oss120b or qwen38, got $MODEL"; exit 2 ;;
esac
CONFIGS=${CONFIGS:-none docs tool}
TOKENS=${TOKENS:-2500000}
REPEATS=${REPEATS:-20}
JOBS=${JOBS:-32}
SUBMIT=${SUBMIT:-1}
SCR=/capstor/scratch/cscs/ybudanaz/x86_64
ROOT=$SCR/alloy-e3
IMAGES=$ROOT/images  # <name>.sqsh and <name>.toml (EDF) per ault image, from agents/e3_beverin_images.sh
BENCH=$SCR/hpcagent-bench  # the bench checkout: qwen38's chat template
HF_HOME=/iopsstor/scratch/cscs/ybudanaz/.hpcagentbench-cache/hf
KEY_FILE=$ROOT/.key/e3-serve.key  # on /capstor: the CE steps mount it, home they may not
SBATCH="sbatch --parsable -A a-g34 -p mi300 -N 1 --exclusive --mem=0 --gpus-per-node=4 -t 1-00:00:00 -J e3-$STUDY-$MODEL"
on_beverin() { if [[ $(hostname) == beverin* ]]; then bash -c "$1"; else ssh beverin "$1"; fi; }
if [[ -n ${RESUME:-} ]]; then  # RESUME=<run folder>: submit its job again, keeping every finished episode
  on_beverin "$SBATCH -o $RESUME/e3-%j.out $RESUME/job.sh"
  echo "$RESUME"
  exit
fi
# v2 (12-04): runs start afresh under $ROOT-v2; the v1 runs stay in $ROOT/e3-*, kept, not used
# feedback configurations (docs-score, tool-score) get their own study folder, never mixed with blind runs
SCORED=$(case " $CONFIGS " in *-score\ *) echo -score;; esac)
RUN=$ROOT-v2/e3-$STUDY$SCORED/$MODEL-local-$(date +%Y%m%d-%H%M%S)-$(git -C "$HERE" rev-parse --short HEAD)
# Every path the job reads, checked before the allocation: the key, the study's build image, the model's checkpoint,
# and qwen38's chat template.
case $STUDY in softhier) IMAGE=softhier-v1 ;; tensix) IMAGE=tt-metalium-v0.63.0 ;; mi300a) IMAGE=rocm72 ;;
  gh200|avx512) IMAGE=judge-nvidia-x86_64 ;; *) echo "unknown study $STUDY"; exit 2 ;; esac
NEED="$KEY_FILE $IMAGES/$IMAGE.toml $IMAGES/$IMAGE.sqsh $HF_HOME/hub/models--${CHECKPOINT//\//--}"
[ "$MODEL" != qwen38 ] || NEED="$NEED $BENCH/containers/inference/chat-template-qwen38.jinja"
on_beverin "for f in $NEED; do test -e \$f || { echo \"missing \$f: run agents/e3_beverin_images.sh or fetch it\"; exit 2; }; done"
on_beverin "mkdir -p $RUN/serve && chmod 700 $RUN/serve && setfacl -b -k $RUN/serve"  # scratch's default ACLs off
git -C "$HERE" archive --prefix=alloy/ HEAD | on_beverin "tar xf - -C $RUN"
# One venv per alloy commit, shared by every run at that commit (a venv is about 18k inodes). The login node reaches
# PyPI; compute nodes need not.
SHA=$(git -C "$HERE" rev-parse --short HEAD)
on_beverin "cd $ROOT && if [ ! -x venv-$SHA/bin/python ]; then rm -rf src-$SHA venv-$SHA && cp -r $RUN/alloy src-$SHA \
  && /usr/bin/python3.12 -m venv venv-$SHA && venv-$SHA/bin/pip install -q -e src-$SHA; fi && ln -s $ROOT/venv-$SHA $RUN/venv"
[ $# -eq 0 ] || for task in "$@"; do for config in $CONFIGS; do for rep in $(seq 1 "$REPEATS"); do
  echo "$task $config $rep"; done; done; done | on_beverin "cat > $RUN/episodes.txt"  # without TASKS: every task
printf '{"url": "http://127.0.0.1:30000/v1", "model": "%s", "key_file": "%s"}\n' "$CHECKPOINT" "$KEY_FILE" \
  | on_beverin "cat > $RUN/endpoint.json"
on_beverin "cat > $RUN/job.sh" <<EOF
#!/bin/bash -l
set -uo pipefail
cd $RUN
case "\$(stat -c %a:%U $KEY_FILE)" in 600:ybudanaz|400:ybudanaz) ;; *) echo "$KEY_FILE: must be mode 600 or 400, ours"; exit 4 ;; esac
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; export no_proxy=127.0.0.1,localhost
# The server step: the node's 4 GPUs and 32 of its 128 cores; the agents and build_check steps share the rest.
# Every step overlaps so a build_check never waits on the server's allocation.
serve() {
  srun --overlap --ntasks=1 --cpus-per-task=32 --export=ALL --environment="\$1" env HF_HUB_OFFLINE=1 HF_HOME=$HF_HOME "\${@:2}"
}
umask 077
if [ $MODEL = oss120b ]; then  # vLLM checks VLLM_API_KEY, read from the key file inside the step, never argv
  serve hpcagent-bench-vllm-mi300-latest bash -c 'VLLM_API_KEY=\$(cat $KEY_FILE) exec "\$@"' key-loader \\
    /usr/bin/python3 -m vllm.entrypoints.cli.main serve $CHECKPOINT --served-model-name $CHECKPOINT \\
    --tensor-parallel-size 4 --dtype bfloat16 --load-format safetensors --safetensors-load-strategy prefetch \\
    --generation-config auto --enable-auto-tool-choice --tool-call-parser openai --reasoning-parser openai_gptoss \\
    --max-model-len 131072 --gpu-memory-utilization 0.70 --max-num-seqs 128 --host 127.0.0.1 --port 30000 \\
    > serve/server-\$SLURM_JOB_ID.log 2>&1 &
else  # SGLang reads the key from its --config yaml (the server log prints server_args, so it stays in serve/, mode 700)
  printf 'api-key: %s\n' "\$(cat $KEY_FILE)" > serve/auth.yaml
  serve hpcagent-bench-sglang-mi300-latest env SGLANG_USE_AITER=1 SGLANG_SET_CPU_AFFINITY=0 SGLANG_WARMUP_TIMEOUT=1800 \\
    /opt/venv/bin/python3 -m sglang.launch_server --config $RUN/serve/auth.yaml --model-path $CHECKPOINT \\
    --served-model-name $CHECKPOINT --tp-size 4 --mem-fraction-static 0.306 --attention-backend aiter \\
    --chat-template $BENCH/containers/inference/chat-template-qwen38.jinja --trust-remote-code --language-only \\
    --kv-cache-dtype fp8_e4m3 --watchdog-timeout 1800 --context-length 262144 --mamba-full-memory-ratio 0.5 \\
    --max-running-requests 128 --reasoning-parser qwen3 --tool-call-parser qwen3_coder --enable-cache-report \\
    --host 127.0.0.1 --port 30000 > serve/server-\$SLURM_JOB_ID.log 2>&1 &
fi
server=\$!
trap 'kill \$server 2>/dev/null; rm -f serve/auth.yaml' EXIT
deadline=\$((\$(date +%s) + 3600))
until [ "\$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:30000/health)" = 200 ]; do
  kill -0 \$server 2>/dev/null || { echo "server exited before /health"; tail -30 serve/server-\$SLURM_JOB_ID.log | grep -v api; exit 5; }
  (( \$(date +%s) < deadline )) || { echo "server not ready in 1 h"; exit 5; }
  sleep 15
done
# The key gate: 401 without it, 200 with it (the key reaches curl on stdin, never argv).
[ "\$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:30000/v1/models)" = 401 ] || { echo "served without the key"; exit 6; }
code=\$(printf 'Authorization: Bearer %s\n' "\$(cat $KEY_FILE)" | curl -s -o /dev/null -w '%{http_code}' -H @- http://127.0.0.1:30000/v1/models)
[ "\$code" = 200 ] || { echo "the key is refused: \$code"; exit 6; }
echo "server ready: $CHECKPOINT on \$(hostname)"
done_files() { find submissions -maxdepth 2 -name run.json 2>/dev/null | wc -l; }
before=\$(done_files)
# The episodes in the background, and a watchdog on the server: an agent retries a refused request forever, so a
# server that died would hold every episode until the time limit.
PYTHON=$RUN/venv/bin/python GRADE=0 SOFTHIER_IMAGE=$IMAGES/softhier-v1.toml TENSIX_IMAGE=$IMAGES/tt-metalium-v0.63.0.toml \\
  NVIDIA_IMAGE=$IMAGES/judge-nvidia-x86_64.toml ROCM_IMAGE=$IMAGES/rocm72.toml CONFIGS="$CONFIGS" TOKENS=$TOKENS \\
  REPEATS=$REPEATS MODEL=$MODEL JOBS=$JOBS timeout 22.5h bash alloy/agents/e3_episodes.sh $STUDY $RUN $RUN/endpoint.json &
episodes=\$!
down=0
while kill -0 \$episodes 2>/dev/null; do
  sleep 60
  if kill -0 \$server 2>/dev/null && [ "\$(curl -s -m 60 -o /dev/null -w '%{http_code}' http://127.0.0.1:30000/health)" = 200 ]; then
    down=0
  else
    down=\$((down + 1))
  fi
  if (( down >= 5 )); then  # 5 min without the server: stop the episodes; the cut ones are archived and rerun
    echo "server lost at \$(date -Is), stopping the episodes"; tail -30 serve/server-\$SLURM_JOB_ID.log | grep -v api
    pkill -u \$USER -f "$RUN/alloy/agents/run_agent.py"; kill \$episodes 2>/dev/null; break
  fi
done
wait \$episodes
left=0; while read -r task config rep; do [ -s submissions/\$task-$MODEL-\$config-r\${rep:-1}/run.json ] || left=\$((left + 1)); done < episodes.txt
echo "episodes left: \$left, finished this job: \$((\$(done_files) - before))"
# Again while episodes are left and this job finished one; a job that finished none crashed.
(( left == 0 || \$(done_files) == before )) || $SBATCH -o $RUN/e3-%j.out $RUN/job.sh
EOF
if [ "$SUBMIT" = 1 ]; then
  on_beverin "$SBATCH -o $RUN/e3-%j.out $RUN/job.sh"
else
  echo "staged, not submitted: $SBATCH -o $RUN/e3-%j.out $RUN/job.sh"
fi
echo "$RUN"

#!/usr/bin/env bash
# GRPO training for ICT (In-Context Training) task (4x H100 80GB cluster, 2+2 split).
# GPUs 0-1: Actor vLLM (Qwen2.5-7B-Instruct, tensor-parallel=2)
# GPUs 2-3: GRPO training (actor, ref, rollout)
#
# The reward function re-runs the original env_ids from the dataset with the
# generated system prompt via MetaGym's ALFWorldMetaEnv.
#
# Prerequisites:
#   dataset/data.jsonl and dataset/data_val.jsonl must exist
#   $ALFWORLD_DATA set to ALFWorld data directory
set -euo pipefail

unset CC CXX
unset MASTER_ADDR MASTER_PORT MASTER_ADDR_FAMILY

# === Configuration (4x H100 80GB, 2+2 split) ===
ACTOR_GPU="0,1"
TRAIN_GPUS="2,3"
VLLM_PORT="8000"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR=
CHECKPOINT_DIR=

POLICY_MODEL="$MODEL_DIR/Qwen2.5-7B-Instruct"
ACTOR_MODEL="$MODEL_DIR/Qwen2.5-7B-Instruct"
DATA_DIR="$SCRIPT_DIR/dataset/alfworld_k3/parquet"
REWARD_PATH="$SCRIPT_DIR/reward.py"
EXP_NAME="alfworld_k3"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="$SCRIPT_DIR/logs/${EXP_NAME}_${TIMESTAMP}"

# === Convert dataset to parquet ===
echo "Converting dataset to parquet..."
python3 "$SCRIPT_DIR/dataset_to_parquet.py" \
  --train "$SCRIPT_DIR/dataset/alfworld_k3/data.jsonl" \
  --val   "$SCRIPT_DIR/dataset/alfworld_k3/data_val.jsonl" \
  --output-dir "$DATA_DIR"

# === Validation ===
[[ ! -f "$REWARD_PATH" ]] && echo "Missing: $REWARD_PATH" >&2 && exit 1
[[ ! -f "$DATA_DIR/train.parquet" ]] && echo "Missing: $DATA_DIR/train.parquet" >&2 && exit 1
[[ ! -f "$DATA_DIR/val.parquet" ]] && echo "Missing: $DATA_DIR/val.parquet" >&2 && exit 1

# === Environment ===
export RAY_DEDUP_LOGS="0"
# Prevent verl from packaging the cwd
RAY_EMPTY_WD="/tmp/ray_wd_$$"
mkdir -p "$RAY_EMPTY_WD"
export RAY_JOB_CONFIG_JSON_ENV_VAR="{\"runtime_env\": {\"working_dir\": \"$RAY_EMPTY_WD\"}}"
# Ray sockets live under RAY_TMPDIR. On Slingshot/HSN clusters the home directory
# path is long enough that Ray's AF_UNIX socket paths exceed the 107-byte kernel limit,
# causing silent bind failures. We keep the actual files in quota space (~/) but expose
# them via a short /tmp symlink so socket paths stay well under the limit.
RAY_ACTUAL_TMPDIR="$HOME/tmp/ray_$$"
mkdir -p "$RAY_ACTUAL_TMPDIR"
ln -sf "$RAY_ACTUAL_TMPDIR" "/tmp/ray_$$"
export RAY_TMPDIR="/tmp/ray_$$"
export PYTHONPATH="$SCRIPT_DIR/verl:${PYTHONPATH:-}"
# Reward function env vars (forwarded to Ray workers below)
export AGENT_VLLM_URL="http://localhost:${VLLM_PORT}/v1"
export AGENT_MODEL="Qwen2.5-7B-Instruct"
export AGENT_MAX_STEPS="25"
export ALFWORLD_DATA="${ALFWORLD_DATA:-$HOME/.cache/alfworld}"
export ICT_LOG_DIR="$LOG_DIR/training_logs"

mkdir -p "$LOG_DIR"
echo "Logs: $LOG_DIR"

# === Cleanup handler ===
VLLM_PID=""
cleanup() {
  local ray_session
  ray_session=$(ls -td "$RAY_TMPDIR"/ray/session_* 2>/dev/null | head -1)
  [[ -n "$ray_session" ]] && cp -r "$ray_session/logs" "$LOG_DIR/ray_session_logs" 2>/dev/null || true
  [[ -n "$VLLM_PID" ]] && kill "$VLLM_PID" 2>/dev/null || true
  ray stop 2>/dev/null || true
  rm -f "/tmp/ray_$$"
}
trap cleanup EXIT INT TERM

# === Start Actor vLLM on GPUs 0-1 ===
# Parameters match MetaGym's launch_vllm_server() defaults so standalone
# Actor evaluation (outside training) uses the same server configuration.
echo "Starting Actor vLLM (${ACTOR_MODEL}) on GPUs ${ACTOR_GPU}..."

if lsof -ti :"$VLLM_PORT" >/dev/null 2>&1; then
  echo "Port $VLLM_PORT already in use — killing stale process..." >&2
  lsof -ti :"$VLLM_PORT" | xargs kill -9 2>/dev/null || true
  sleep 2
fi

CUDA_VISIBLE_DEVICES="$ACTOR_GPU" python -m vllm.entrypoints.openai.api_server \
  --model "$ACTOR_MODEL" \
  --port "$VLLM_PORT" \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.9 \
  --max-model-len 32768 \
  --dtype bfloat16 \
  --served-model-name Qwen2.5-7B-Instruct \
  --enable-prefix-caching \
  --uvicorn-log-level warning \
  > "$LOG_DIR/actor_vllm.log" 2>&1 &
VLLM_PID=$!

echo "Waiting for Actor vLLM (up to 10 min)..."
for i in {1..300}; do
  curl -s "http://localhost:${VLLM_PORT}/health" >/dev/null 2>&1 && break
  kill -0 "$VLLM_PID" 2>/dev/null || {
    echo "Actor vLLM process died. Log tail:" >&2
    tail -30 "$LOG_DIR/actor_vllm.log" >&2
    exit 1
  }
  if [ $((i % 30)) -eq 0 ]; then echo "  still waiting... ${i}s" >&2; fi
  sleep 2
done
if ! curl -s "http://localhost:${VLLM_PORT}/health" >/dev/null 2>&1; then
  echo "Actor vLLM timeout. Log tail:" >&2
  tail -30 "$LOG_DIR/actor_vllm.log" >&2
  exit 1
fi
echo "Actor vLLM ready."

# === Run GRPO training on GPUs 2-3 ===
echo "Starting GRPO training (${POLICY_MODEL}) on GPUs ${TRAIN_GPUS}..."

export CUDA_VISIBLE_DEVICES="$TRAIN_GPUS"

# On HSN/Slingshot, ray.init() hangs when it tries to start and connect to a Ray
# head node in the same call — the high-speed network interface doesn't support
# self-connections during init. Starting the head separately first and then
# connecting via address= avoids the deadlock.
ray stop 2>/dev/null || true
ray start --head --node-ip-address=127.0.0.1 --disable-usage-stats \
  --object-store-memory=4000000000 --num-cpus=16
echo "Ray started."

python3 -m verl.trainer.main_ppo \
  +ray_kwargs.ray_init.address=127.0.0.1:6379 \
  +ray_kwargs.ray_init.runtime_env.env_vars.AGENT_VLLM_URL="$AGENT_VLLM_URL" \
  +ray_kwargs.ray_init.runtime_env.env_vars.AGENT_MODEL="$AGENT_MODEL" \
  +ray_kwargs.ray_init.runtime_env.env_vars.AGENT_MAX_STEPS="'$AGENT_MAX_STEPS'" \
  +ray_kwargs.ray_init.runtime_env.env_vars.ALFWORLD_DATA="$ALFWORLD_DATA" \
  +ray_kwargs.ray_init.runtime_env.env_vars.ICT_LOG_DIR="$ICT_LOG_DIR" \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  data.train_files="$DATA_DIR/train.parquet" \
  data.val_files="$DATA_DIR/val.parquet" \
  data.train_batch_size=16 \
  data.max_prompt_length=8192 \
  data.max_response_length=2048 \
  data.filter_overlong_prompts=True \
  data.truncation=left \
  actor_rollout_ref.model.path="$POLICY_MODEL" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=3e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=16 \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=10240 \
  actor_rollout_ref.actor.ppo_epochs=2 \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.ref.fsdp_config.param_offload=False \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
  actor_rollout_ref.rollout.max_model_len=10240 \
  actor_rollout_ref.rollout.prompt_length=8192 \
  actor_rollout_ref.rollout.response_length=2048 \
  actor_rollout_ref.rollout.max_num_batched_tokens=10240 \
  actor_rollout_ref.rollout.max_num_seqs=32 \
  actor_rollout_ref.rollout.enforce_eager=False \
  actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.val_kwargs.n=1 \
  actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=4096 \
  trainer.critic_warmup=0 \
  trainer.logger='["console","wandb"]' \
  trainer.default_local_dir="$CHECKPOINT_DIR/ict_grpo/$EXP_NAME" \
  trainer.project_name=ict_grpo \
  trainer.experiment_name="$EXP_NAME" \
  trainer.n_gpus_per_node=2 \
  trainer.nnodes=1 \
  trainer.total_epochs=10 \
  trainer.val_before_train=True \
  trainer.save_freq=10 \
  trainer.test_freq=5 \
  ++custom_reward_function.path="$REWARD_PATH" \
  ++custom_reward_function.name=compute_score

echo "Training complete."
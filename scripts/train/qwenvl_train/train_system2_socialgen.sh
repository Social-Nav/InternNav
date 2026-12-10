#!/bin/bash
# Stage1 System2 finetune on a custom SocialNav dataset.
# Single node, 7x A100 80G (GPUs 0,1,2,3,5,6,7), including shared GPUs 2,5.
#
# Prereqs:
#   1. Official System2 weights, in a dir whose name contains "qwen2.5" and
#      NOT "internvla-n1-system2" (see the trainer's model class dispatch):
#        huggingface-cli download InternRobotics/InternVLA-N1-System2 \
#          --local-dir checkpoints/qwen2.5-vl-n1s2-base
#   2. socialnav_132cm_30_30 registered in internvla_n1_lerobot_dataset.py data_dict
#
# Must be run from the repo root; the trainer does a bare `import qwenvl_base`.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

# BENCHMARK_ONLY=1 with MAX_STEPS > 0 measures optimizer updates without exporting weights.

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,5,6,7}"
IFS=, read -r -a gpu_ids <<< "$CUDA_VISIBLE_DEVICES"
nproc_per_node=${#gpu_ids[@]}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export SOCIALGEN_DATA_ROOT="${SOCIALGEN_DATA_ROOT:-traj_data/social_gen/grscenes}"

deepspeed="${DEEPSPEED_CONFIG:-scripts/train/qwenvl_train/zero2.json}"
# Fused AdamW avoids large temporary optimizer allocations.
optim=adamw_torch_fused
llm=checkpoints/qwen2.5-vl-n1s2-base

# 7 GPUs x bs2 x accumulation 2 = effective batch size 28.
batch_size="${BATCH_SIZE:-2}"
grad_accum_steps="${GRAD_ACCUM_STEPS:-2}"
lr=2e-5
vision_tower_lr=5e-6

max_pixels=313600
min_pixels=3136

vln_datasets=socialnav_132cm_30_30
# Number of times each turn sample is included. 1 keeps the original ratio;
# 0 removes turn samples; values above 1 oversample turns.
turn_sample_repeat=1

run_name="${RUN_NAME:-InternVLA-N1-System2-SocialGen-10k-1ep-20261107}"
output_dir="${OUTPUT_DIR:-checkpoints/${run_name}}"
max_steps="${MAX_STEPS:--1}"
num_epochs="${NUM_TRAIN_EPOCHS:-1.0}"
num_workers="${DATALOADER_NUM_WORKERS:-8}"
benchmark_only="${BENCHMARK_ONLY:-0}"
save_strategy="${SAVE_STRATEGY:-steps}"
logging_steps="${LOGGING_STEPS:-10}"
if (( max_steps > 0 )); then
    save_strategy="${SAVE_STRATEGY:-no}"
    logging_steps="${LOGGING_STEPS:-1}"
fi
if [[ "$benchmark_only" == 1 ]]; then
    (( max_steps > 0 )) || { echo 'BENCHMARK_ONLY=1 requires MAX_STEPS > 0' >&2; exit 1; }
    save_strategy=no
    logging_steps=1
fi
printf 'GPUs=%s processes=%s batch/GPU=%s accumulation=%s global_batch=%s epochs=%s max_steps=%s workers/rank=%s\n' \
    "$CUDA_VISIBLE_DEVICES" "$nproc_per_node" "$batch_size" "$grad_accum_steps" \
    "$((nproc_per_node * batch_size * grad_accum_steps))" "$num_epochs" "$max_steps" "$num_workers"
printf 'Dataset=%s\nDeepSpeed=%s\nOutput=%s\n' \
    "$(readlink -f "$SOCIALGEN_DATA_ROOT")" "$deepspeed" "$output_dir"
[[ -d "$SOCIALGEN_DATA_ROOT" ]] || { echo 'Dataset directory missing' >&2; exit 1; }
[[ -f "$deepspeed" ]] || { echo 'DeepSpeed config missing' >&2; exit 1; }

torchrun --standalone --nnodes=1 --nproc_per_node="$nproc_per_node" \
    internnav/trainer/internvla_n1_trainer.py \
    --deepspeed "${deepspeed}" \
    --optim ${optim} \
    --model_name_or_path "${llm}" \
    --vln_dataset_use ${vln_datasets} \
    --data_flatten False \
    --tune_mm_vision True \
    --tune_mm_mlp True \
    --tune_mm_llm True \
    --bf16 \
    \
    --num_history 8 \
    --data_augmentation True \
    --resize_h 384 \
    --resize_w 384 \
    --sample_step 3 \
    --num_future_steps 15 \
    --turn_sample_repeat ${turn_sample_repeat} \
    --predict_step_num 32 \
    --pixel_goal_only False \
    --system1 "none" \
    \
    --output_dir "${output_dir}" \
    --num_train_epochs "${num_epochs}" \
    --max_steps "${max_steps}" \
    --benchmark_only "${benchmark_only}" \
    --step_telemetry True \
    --logging_nan_inf_filter False \
    --seed 42 \
    --data_seed 42 \
    --per_device_train_batch_size ${batch_size} \
    --gradient_accumulation_steps ${grad_accum_steps} \
    --max_pixels ${max_pixels} \
    --min_pixels ${min_pixels} \
    --eval_strategy "no" \
    --save_strategy "${save_strategy}" \
    --save_steps 3000 \
    --save_total_limit 5 \
    --learning_rate ${lr} \
    --vision_tower_lr ${vision_tower_lr} \
    --weight_decay 0 \
    --warmup_ratio 0.003 \
    --max_grad_norm 1 \
    --lr_scheduler_type "cosine" \
    --logging_steps "${logging_steps}" \
    --model_max_length 8192 \
    --gradient_checkpointing True \
    --dataloader_num_workers "${num_workers}" \
    --run_name "${run_name}" \
    --logging_dir "${output_dir}/tensorboard_logs" \
    --report_to tensorboard

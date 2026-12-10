#!/bin/bash
# Finetune System 1 and latent queries on the chosen SocialGen trajectories.
# SYSTEM2_CKPT selects the Stage 1 export. SYSTEM1 selects the matching seed
# (navdp_async uses RGB-D, nextdit_async uses RGB). Set SOCIALGEN_DATA_ROOT
# and CUDA_VISIBLE_DEVICES to select the dataset and training GPUs.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

# Overrides: CUDA_VISIBLE_DEVICES, BATCH_SIZE, GRAD_ACCUM_STEPS,
# DEEPSPEED_CONFIG, RUN_NAME, OUTPUT_DIR, MAX_STEPS; Stage2 also SYSTEM2_CKPT.
# BENCHMARK_ONLY=1 with MAX_STEPS > 0 performs timed updates without exporting weights.

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,6,7}"
IFS=, read -r -a gpu_ids <<< "$CUDA_VISIBLE_DEVICES"
nproc_per_node=${#gpu_ids[@]}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
data_root="${SOCIALGEN_DATA_ROOT:-traj_data/social_gen/grscenes}"

deepspeed="${DEEPSPEED_CONFIG:-scripts/train/qwenvl_train/zero2.json}"

# Keep the original per-GPU batch and gradient accumulation settings.
# Seven GPUs x batch 6 x accumulation 2 give an effective batch size of 84.
batch_size="${BATCH_SIZE:-6}"
grad_accum_steps="${GRAD_ACCUM_STEPS:-2}"
lr=1e-4

max_pixels=313600
min_pixels=3136

vln_datasets=socialnav_132cm_30_30

system1="${SYSTEM1:-navdp_async}"
case "$system1" in
    navdp_async) seed_model=InternVLA-N1-w-NavDP ;;
    nextdit_async) seed_model=InternVLA-N1-DualVLN ;;
    *) echo "Unsupported SocialGen System 1: $system1" >&2; exit 1 ;;
esac
system1_ckpt="${SYSTEM1_CKPT:-checkpoints/$seed_model}"
run_name="${RUN_NAME:-${seed_model}-SocialGen-10k-1ep-20261109}"
output_dir="${OUTPUT_DIR:-checkpoints/${run_name}}"
max_steps="${MAX_STEPS:--1}"
epochs="${NUM_TRAIN_EPOCHS:-1}"
benchmark_only="${BENCHMARK_ONLY:-0}"
save_strategy="${SAVE_STRATEGY:-steps}"
logging_steps="${LOGGING_STEPS:-10}"
if (( max_steps > 0 )); then
    save_strategy="${SAVE_STRATEGY:-no}"
    logging_steps=1
fi
printf 'GPUs=%s processes=%s batch/GPU=%s accumulation=%s global_batch=%s epochs=%s max_steps=%s\n' \
    "$CUDA_VISIBLE_DEVICES" "$nproc_per_node" "$batch_size" "$grad_accum_steps" \
    "$((nproc_per_node * batch_size * grad_accum_steps))" "$epochs" "$max_steps"
printf 'Dataset=%s\nDeepSpeed=%s\nOutput=%s\n' \
    "$(readlink -f "$data_root")" "$deepspeed" "$output_dir"
[[ -d "$data_root" ]] || { echo 'Dataset directory missing' >&2; exit 1; }
[[ -f "$deepspeed" ]] || { echo 'DeepSpeed config missing' >&2; exit 1; }

# Stage1 checkpoint. Must contain "internvla-n1-system2".
system2_ckpt="${SYSTEM2_CKPT:-checkpoints/InternVLA-N1-System2-SocialGen-10k-1ep-20261107}"
for required in config.json preprocessor_config.json tokenizer_config.json; do
    [[ -f "$system2_ckpt/$required" ]] || {
        echo "Stage1 export incomplete: $system2_ckpt/$required missing" >&2; exit 1;
    }
done
compgen -G "$system2_ckpt/*.safetensors" >/dev/null || {
    echo "Stage1 weights missing: $system2_ckpt" >&2; exit 1;
}

python - "$system1" "$system1_ckpt/config.json" <<'PY'
import json, sys
with open(sys.argv[2]) as stream:
    architecture = json.load(stream)["system1"]
if architecture != sys.argv[1]:
    raise SystemExit(f"System 1 seed is {architecture}, requested {sys.argv[1]}")
PY
printf 'System2=%s\nSystem1=%s seed=%s\n' "$system2_ckpt" "$system1" "$system1_ckpt"

torchrun --standalone --nnodes=1 --nproc_per_node="$nproc_per_node" \
    internnav/trainer/internvla_n1_trainer.py \
    --deepspeed "${deepspeed}" \
    --model_name_or_path "${system2_ckpt}" \
    --vln_dataset_use ${vln_datasets} \
    --data_flatten False \
    --tune_mm_vision False \
    --tune_mm_mlp False \
    --tune_mm_llm False \
    --bf16 \
    \
    --num_history 8 \
    --data_augmentation True \
    --resize_h 384 \
    --resize_w 384 \
    --sample_step 3 \
    --num_future_steps 15 \
    --predict_step_num 32 \
    --pixel_goal_only True \
    --system1 "${system1}" \
    --system1_ckpt "${system1_ckpt}" \
    \
    --output_dir "${output_dir}" \
    --num_train_epochs "${epochs}" \
    --max_steps "${max_steps}" \
    --benchmark_only "${benchmark_only}" \
    --step_telemetry "${STEP_TELEMETRY:-0}" \
    --logging_nan_inf_filter False \
    --seed 42 \
    --data_seed 42 \
    --per_device_train_batch_size ${batch_size} \
    --gradient_accumulation_steps ${grad_accum_steps} \
    --max_pixels ${max_pixels} \
    --min_pixels ${min_pixels} \
    --eval_strategy "no" \
    --save_strategy "${save_strategy}" \
    --save_steps "${SAVE_STEPS:-3000}" \
    --save_total_limit 5 \
    --learning_rate ${lr} \
    --weight_decay 0 \
    --warmup_ratio 0.003 \
    --max_grad_norm 1 \
    --lr_scheduler_type "cosine_with_min_lr" \
    --lr_scheduler_kwargs '{"min_lr": 1e-05}' \
    --logging_steps "${logging_steps}" \
    --model_max_length 8192 \
    --gradient_checkpointing True \
    --dataloader_num_workers "${DATALOADER_NUM_WORKERS:-12}" \
    --run_name "${run_name}" \
    --logging_dir "${output_dir}/tensorboard_logs" \
    --report_to tensorboard

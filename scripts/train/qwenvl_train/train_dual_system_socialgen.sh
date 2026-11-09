#!/bin/bash
# Stage2 dual-system finetune on a custom SocialNav dataset.
# Single node, 7x A100 80G (GPUs 0,1,2,3,4,6,7), including shared GPU 2.
#
# Trains System 1 (trajectory diffusion) + latent_queries on top of a frozen
# System 2. In the trainer, tune_mm_* False freezes the whole VLM, then the
# 'navdp' branch re-enables System 1 except its RGB backbone, plus
# latent_queries (prompt tuning, paper sec 3.2).
#
# Prereqs:
#   1. Stage1 must be finished. --model_name_or_path points at its output dir,
#      whose name must contain "internvla-n1-system2" so the trainer's string
#      dispatch loads InternVLAN1ForCausalLM -- the only class that carries
#      the System 1 modules. The Stage1 one-epoch run produces
#      checkpoints/InternVLA-N1-System2-SocialGen-10k-1ep-20261107, which matches.
#   2. Depth-Anything-V2 ViT-S weights on disk for rgb_model:
#        depth_anything_v2_metric_hypersim_vits.pth  (see internvla_n1_arch.py:37)
#   3. socialnav_132cm_30_30 registered in internvla_n1_lerobot_dataset.py data_dict
#   4. Matching RGB and depth frames for the NavDP RGB-D encoder.
#
# --pixel_goal_only True turns on trajectory supervision. This fork subsamples
# logged poses every TRAJ_ARC_INTERVAL (0.1 m) of arc instead of interpolating;
# upstream's >0.2236 m step filter dropped every frame of a 30 FPS capture and
# silently trained "stand still". On a new capture, dump one batch and confirm
# traj_poses.abs().sum() > 0.
#
# Must be run from the repo root; the trainer does a bare `import qwenvl_base`.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

# Overrides: CUDA_VISIBLE_DEVICES, BATCH_SIZE, GRAD_ACCUM_STEPS,
# DEEPSPEED_CONFIG, RUN_NAME, OUTPUT_DIR, MAX_STEPS; Stage2 also SYSTEM2_CKPT.
# MAX_STEPS > 0 enables a short run with per-step logging and final export only.

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,6,7}"
IFS=, read -r -a gpu_ids <<< "$CUDA_VISIBLE_DEVICES"
nproc_per_node=${#gpu_ids[@]}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8

deepspeed="${DEEPSPEED_CONFIG:-scripts/train/qwenvl_train/zero2.json}"

# Keep the original per-GPU batch and gradient accumulation settings.
# Seven GPUs x batch 6 x accumulation 2 give an effective batch size of 84.
batch_size="${BATCH_SIZE:-6}"
grad_accum_steps="${GRAD_ACCUM_STEPS:-2}"
lr=1e-4

max_pixels=313600
min_pixels=3136

vln_datasets=socialnav_132cm_30_30

run_name="${RUN_NAME:-InternVLA-N1-w-NavDP-SocialGen-10k-1ep-20261109}"
output_dir="${OUTPUT_DIR:-checkpoints/${run_name}}"
max_steps="${MAX_STEPS:--1}"
save_strategy=steps
logging_steps=10
if (( max_steps > 0 )); then
    save_strategy=no
    logging_steps=1
fi
printf 'GPUs=%s processes=%s batch/GPU=%s accumulation=%s global_batch=%s epochs=1 max_steps=%s\n' \
    "$CUDA_VISIBLE_DEVICES" "$nproc_per_node" "$batch_size" "$grad_accum_steps" \
    "$((nproc_per_node * batch_size * grad_accum_steps))" "$max_steps"
printf 'Dataset=%s\nDeepSpeed=%s\nOutput=%s\n' \
    "$(readlink -f traj_data/social_gen/grscenes)" "$deepspeed" "$output_dir"
[[ -d traj_data/social_gen/grscenes ]] || { echo 'Dataset directory missing' >&2; exit 1; }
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

# Seed System 1 with a checkpoint matching its architecture.
# Keep the NavDP architecture and its seed checkpoint paired.
system1=navdp_async
system1_ckpt=checkpoints/InternVLA-N1-w-NavDP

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
    --system1 ${system1} \
    --system1_ckpt ${system1_ckpt} \
    \
    --output_dir "${output_dir}" \
    --num_train_epochs 1.0 \
    --max_steps "${max_steps}" \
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
    --weight_decay 0 \
    --warmup_ratio 0.003 \
    --max_grad_norm 1 \
    --lr_scheduler_type "cosine_with_min_lr" \
    --lr_scheduler_kwargs '{"min_lr": 1e-05}' \
    --logging_steps "${logging_steps}" \
    --model_max_length 8192 \
    --gradient_checkpointing True \
    --dataloader_num_workers 12 \
    --run_name "${run_name}" \
    --logging_dir "${output_dir}/tensorboard_logs" \
    --report_to tensorboard

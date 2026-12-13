#!/usr/bin/env bash
#SBATCH --job-name=ft-planner
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=c23g
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=48
#SBATCH --mem=400G
#SBATCH --time=07:30:00   # hard cap: 4 GPUs x 7.5 h = 30 GPU-h (user 11-12: up to 45 GPU-h on CLAIX in total)
#SBATCH --output=logs/%x-%j.out
# Planner fine-tune (2026-11-11), longer run on CLAIX: MolmoBot-DROID on the clean scripted-planner demos generated on the
# board episodes (our workstation sim/planner/, one-grasp demos only: selfimit/planner_v4_g1 = pick 1308, pnp 1162, colour 470, next-to 372
# from passes 1-15, colour/next-to passes 1-51;
# demos that let go and grasp again are dropped, as that pattern hurt si1) plus the MolmoBot
# planner anchors at about half of all samples. Optimiser as nebius/train_planner.sh; colour/next-to rates raised (0.6/0.3 -> 1.0/0.8)
# now that they have 3-4x the demos (rates are explicit shares, not size-scaled; all planner sets stay under one epoch at 10k steps); open/close left out
# (arm poses outside the checkpoint's joint range). FSDP2 shards weights, grads and Adam states over the 4 H100s (on 1 H100
# the unsharded joint fine-tune ran out of memory on 11-09). Checkpoints every 1000 steps, last 5 kept, so the local check picks the step.
# Usage: sbatch claix/ft_planner.slurm <steps> <run_name>      e.g. sbatch claix/ft_planner.slurm 10000 pl1
# On 2 GPUs (one rank per GPU, same global batch): sbatch --gres=gpu:2 --cpus-per-task=24 --mem=200G --time=15:00:00 ...
set -euo pipefail
ROOT=/hpcwork/YOUR_USER/molmobot; cd $ROOT/MolmoBot/MolmoBot
export HF_HOME=$ROOT/.hf HF_HUB_OFFLINE=1 WANDB_MODE=disabled OLMO_SHARED_FS=1 OMP_NUM_THREADS=8 LOG_FILTER_TYPE=rank0_only OLMO_NUM_THREADS_ENV_VAR=8
module purge >/dev/null 2>&1 || true; module load GCC >/dev/null 2>&1 || true
export CC=gcc CXX=g++ TRITON_CACHE_DIR=$ROOT/.triton TORCHINDUCTOR_CACHE_DIR=$ROOT/.inductor
STEPS="${1:-10000}"; RUN="${2:-pl1}"; DBS="${DBS:-4}"; COMPILE="${COMPILE:---compile=null --compile_loss=False}"
P=$ROOT/planner_v4; A=$ROOT/anchors
nvidia-smi -L
.venv/bin/torchrun --nnodes=1 --nproc-per-node=${SLURM_GPUS_ON_NODE:-4} --master_port=29514 \
  launch_scripts/train_molmobot.py $ROOT/ckpt/MolmoBot-DROID \
  --stats_path $ROOT/thinkworld/droid_norm_stats.yaml \
  --action_preset franka_joint --camera_preset franka_one_random_then_wrist \
  --seq_len=928 --n_obs_steps=1 --obs_step_delta=8 \
  --device_batch_size=$DBS --global_batch_size=32 --num_workers 10 --log_interval=10 --no_val \
  --exp_name ft-$RUN \
  --data_paths $P/pick $P/pnp $P/pnp_color $P/pnp_next_to \
    $A/FrankaPickOmniCamConfig/part0 $A/FrankaPickAndPlaceOmniCamConfig/part1 \
    $A/FrankaPickAndPlaceNextToOmniCamConfig/part2 $A/FrankaPickAndPlaceColorOmniCamConfig/part0 \
  --dataset_sample_rates 2 2.5 1.0 0.8 1.6 1.6 1.6 1.6 \
  --weighted_sampling --randomize_prompts --img_aug --furthest_camera_prob 0.5 \
  --ft_llm=True --ft_embedding=ae --optimizer.llm_learning_rate=5e-06 --optimizer.action_expert_learning_rate=2e-05 --scheduler.llm_t_warmup=100 \
  --model.num_flow_timestamps=8 \
  --wandb=null --save_folder=$ROOT/runs/ft-$RUN --max_duration=$STEPS --save_interval=1000 --save_num_checkpoints_to_keep=5 \
  --reset_trainer_state --reset_optimizer_state $COMPILE 2>&1 | grep -vE "FutureWarning|warnings.warn"

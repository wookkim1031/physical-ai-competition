#!/usr/bin/env bash
#SBATCH --job-name=flux-ft-train
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=c23g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:30:00
#SBATCH --output=/hpcwork/YOUR_USER/molmobot/logs/%x-%j.out
# 2026-12-08: first real LoRA fine-tune of FLUX sd-fp8r on our expert demos (pilot 1 + pilot 2).
# Usage: sbatch train_sd_lora.slurm <run name> <steps> [extra train args]
set -uo pipefail
RUN=${1:-pilots_v2}; STEPS=${2:-600}; shift 2 2>/dev/null || shift $#
M=/hpcwork/YOUR_USER/molmobot; cd $M
nvidia-smi --query-gpu=name,memory.total --format=csv
F="apptainer exec --nv --cleanenv --bind $M:/mb --env HF_HOME=/opt/hf,HF_HUB_OFFLINE=1,PYTHONUNBUFFERED=1,PYTHONPATH=/mb/flux_ft router/v7-router.sif /home/johan/flux-test/src/.venv/bin/python /mb/flux_ft/train_sd_lora.py"
P=/opt/flux/weights/droid/variants/sd-fp8r
D=/mb/flux_ft/data/pilots_v2
O=/mb/flux_ft/runs/$RUN
echo "== parity (mean)"; $F parity --policy $P --data $D
echo "== train $STEPS steps"; $F train --policy $P --data $D --val-every 6 --out $O --steps $STEPS --accum 8 --save-every 100 --log-every 10 "$@"
LAST=$(ls $M/flux_ft/runs/$RUN/adapter-*.safetensors | tail -1 | sed "s#$M#/mb#")
echo "== export $LAST"; $F export --policy $P --adapter $LAST --out $O/export
echo DONE

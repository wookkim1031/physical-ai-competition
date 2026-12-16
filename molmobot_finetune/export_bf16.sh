#!/usr/bin/env bash
# CLAIX copy of nebius/export_bf16.sh: unshard a training checkpoint and convert it to a servable bf16 dir (config.yaml + model.pt, ~10 GB).
# Usage: bash export_bf16.sh <run> <step>      e.g. bash export_bf16.sh ft-pl1 10000   -> export/ft-pl1-step10000-bf16
set -euo pipefail
ROOT=/hpcwork/YOUR_USER/molmobot; RUN="$1"; STEP="$2"; MB=$ROOT/MolmoBot/MolmoBot
SRC=$ROOT/runs/$RUN/step$STEP; TMP=$ROOT/export/$RUN-step$STEP-fp32; OUT=$ROOT/export/$RUN-step$STEP-bf16
mkdir -p $TMP; cd $MB
CUDA_VISIBLE_DEVICES="" .venv/bin/python launch_scripts/convert_to_unsharded.py $SRC $TMP 2>&1 | grep -v -i warning | tail -2
CUDA_VISIBLE_DEVICES="" .venv/bin/python $ROOT/tools/convert_ckpt_bf16.py $TMP $OUT 2>&1 | tail -2
rm -rf $TMP; ls -la $OUT; echo "EXPORTED $OUT"

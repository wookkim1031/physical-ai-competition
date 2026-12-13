#!/usr/bin/env bash
#SBATCH --job-name=flux-ft-all1212
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=c23g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/hpcwork/YOUR_USER/molmobot/logs/%x-%j.out
# 2026-12-12: convert every successful expert demo (all runs) and LoRA fine-tune FLUX sd-fp8r on it.
# Usage: sbatch train_all1212.slurm <run name> <steps> [extra train args]
set -uo pipefail
RUN=${1:-all1212}; STEPS=${2:-1200}; shift 2 2>/dev/null || shift $#
M=/hpcwork/YOUR_USER/molmobot; cd $M
nvidia-smi --query-gpu=name,memory.total --format=csv
E=$M/robolab/expert; D=$M/flux_ft/data/all1212; mkdir -p $D
PY=$M/molmospaces/.venv/bin/python
for L in pilot_c1 pilot_c4 pilot2_c4 pilot3_v2 fixtest_v2b explore_v2_p0 explore_v2_p1 v2_extra0 v2_extra1 board_safe_v2 board_v3_p0 board_v3_p1 board_v3_p2 board_v3_p3 fixtest_v3; do
  [ -d $D/$L ] && [ -f $D/$L/.done ] && continue
  echo "== convert $L"; $PY $M/flux_ft/convert_h5.py $D/$L $E/$L && touch $D/$L/.done
done
# drop degenerate episodes (goal already met at reset, < 20 frames)
$PY - $D <<'PY'
import json, sys, shutil
from pathlib import Path
n = bad = 0
for m in Path(sys.argv[1]).glob("*/*/meta.json"):
    n += 1
    if json.loads(m.read_text()).get("n", 999) < 20:
        bad += 1; dst = Path(sys.argv[1] + "_short") / m.parent.parent.name; dst.mkdir(parents=True, exist_ok=True); shutil.move(str(m.parent), str(dst / m.parent.name))
print(f"episodes {n}, moved short {bad}")
PY
du -sh $D; ls -d $D/*/*/ | wc -l
F="apptainer exec --nv --cleanenv --bind $M:/mb --env HF_HOME=/opt/hf,HF_HUB_OFFLINE=1,PYTHONUNBUFFERED=1,PYTHONPATH=/mb/flux_ft router/v7-router.sif /home/johan/flux-test/src/.venv/bin/python /mb/flux_ft/train_sd_lora.py"
P=/opt/flux/weights/droid/variants/sd-fp8r
DATA=$(ls -d $D/*/ | sed "s#$M#/mb#")
O=/mb/flux_ft/runs/$RUN
echo "== train $STEPS steps"; $F train --policy $P --data $DATA --val-every 10 --out $O --steps $STEPS --accum 8 --save-every 100 --log-every 10 "$@"
LAST=$(ls $M/flux_ft/runs/$RUN/adapter-*.safetensors | tail -1 | sed "s#$M#/mb#")
echo "== export $LAST"; $F export --policy $P --adapter $LAST --out $O/export
echo DONE

#!/usr/bin/env bash
#SBATCH --job-name=planner-cpu
#SBATCH --partition=c23ms
#SBATCH --cpus-per-task=48
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=/hpcwork/YOUR_USER/molmobot/logs/%x-%A_%a.out
# 2026-11-19: MolmoSpaces planner demos on CLAIX CPU nodes (user: "data generation with the cpu of claix"; default account, no GPU).
# Same code, patches and sim image as our workstation's sim/planner/run_planner.sh: the molmo-sim image as an Apptainer container, the
# our workstation /work tree (molmospaces 713fd12 + venv, assets, cache, sim/planner) copied to $WORK/mswork and bound at /work.
# Rendering is software EGL (Mesa llvmpipe, EGL_PLATFORM=surfaceless): a pick episode took ~2 min on 4 cores on our workstation.
# One array task = one line of tasks.txt (claix/planner_pool_bench.py): <family> <planner config> <chunk dir>; 12 workers x 4 cores.
# Output: $OUT/<family>_p<1000 + chunk>/<config>/<stamp>/house_*/ (the run name pattern convert_planner.py expects).
# Usage: sbatch --array=1-<n>%<parallel> claix/planner_cpu.slurm <tasks.txt>
set -uo pipefail
TASKS=$1; W=${WORKERS:-12}
read -r FAM CFG CHUNK < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$TASKS")
[ -n "${CHUNK:-}" ] || { echo "no task ${SLURM_ARRAY_TASK_ID} in $TASKS"; exit 0; }
N=$(basename "$CHUNK" | tr -dc 0-9); RUN=${FAM}_p$((1000 + 10#$N))
OUT=/hpcwork/YOUR_USER/molmobot/planner_claix/out; mkdir -p $OUT
SIF=/work/YOUR_USER/simimg/molmo-sim.sif; MS=/work/YOUR_USER/mswork
echo "[$(date -u +%T)] task $SLURM_ARRAY_TASK_ID: $RUN $CFG $CHUNK on $(hostname), $W workers, TMPDIR $(df -h ${TMPDIR:-/tmp} | tail -1 | awk '{print $4}') free"
apptainer exec --cleanenv --bind $MS:/work --bind $OUT:/out --bind $(dirname "$CHUNK"):/bench \
  --pwd /work/home/.cache/positronic/molmospaces/src \
  --env NLTK_DATA=/work/home/nltk_data,XDG_CACHE_HOME=/work/home/.cache,MLSPACES_ASSETS_DIR=/work/assets,MLSPACES_CACHE_DIR=/work/cache,PYOPENGL_PLATFORM=egl,MUJOCO_GL=egl \
  --env EGL_PLATFORM=surfaceless,LP_NUM_THREADS=4,OMP_NUM_THREADS=1,PYTHONPATH=/work/sim/planner:/work/home/.cache/positronic/molmospaces/src \
  $SIF /work/home/.cache/positronic/molmospaces/src/.venv/bin/python molmo_spaces/evaluation/eval_main.py planner_eval_configs:$CFG \
  --benchmark_dir /bench/$(basename "$CHUNK") --num_workers $W --no_wandb --task_horizon_sec 60 --output_dir /out/$RUN
rc=$?
echo "[$(date -u +%T)] exit $rc: $(find $OUT/$RUN -name 'trajectories_*.h5' 2>/dev/null | wc -l) h5 files"

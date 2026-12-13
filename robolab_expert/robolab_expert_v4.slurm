#!/usr/bin/env bash
#SBATCH --job-name=robolab-expert
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=c23g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=/hpcwork/YOUR_USER/molmobot/logs/%x-%j.out
# 2026-11-25: scripted RoboLab expert (robolab_expert/) in the harness's own env, same container and fixes as
# claix/robolab_eval.slurm. Usage:
#   sbatch claix/robolab_expert.slurm <label> <tasks: names,comma | file | all> [episodes=1] [num_envs=1] [extra expert args]
# Code: v2 merged fixes in expert_code_v4/ (2026-12-07)
# Output: /hpcwork/YOUR_USER/molmobot/robolab/expert/<label>/{summary.jsonl,success/,partial/}
set -uo pipefail
LABEL=${1:-smoke}; TASKS=${2:-BananaInBowlTask}; EPS=${3:-1}; NE=${4:-1}; shift 4 2>/dev/null || shift $#
M=/hpcwork/YOUR_USER/molmobot; R=$M/robolab
log(){ echo "[$(date -u +%T)] $*"; }
mkdir -p $R/expert/$LABEL $HOME/.cache/positronic/robolab
[ -e $HOME/.cache/positronic/robolab/src ] || ln -s /rl/src $HOME/.cache/positronic/robolab/src
SIM="apptainer exec --nv --cleanenv --bind $R:/rl --pwd /rl --env PATH=/rl/bin:/rl/uvbin:/usr/local/bin:/usr/bin:/bin,XDG_CACHE_HOME=/rl/home/.cache,UV_CACHE_DIR=/rl/uvcache,UV_PYTHON_INSTALL_DIR=/rl/uvpython,UV_TOOL_DIR=/rl/uvtools,UV_TOOL_BIN_DIR=/rl/uvbin,UV_LINK_MODE=copy,OMNI_KIT_ACCEPT_EULA=Y,ACCEPT_EULA=Y,VK_ICD_FILENAMES=/rl/vk/nvidia_icd.json,VK_DRIVER_FILES=/rl/vk/nvidia_icd.json,LD_LIBRARY_PATH=/rl/libs/usr/lib/x86_64-linux-gnu:/.singularity.d/libs,PYTHONUNBUFFERED=1 /work/YOUR_USER/simimg/molmo-sim.sif"
PP=$(ls -d /hpcwork/YOUR_USER/molmobot/robolab/uvtools/positronic/lib/python3*/site-packages/positronic/simulator | head -1 | sed "s#$R#/rl#")
log "harness at $PP; tasks=$TASKS episodes=$EPS num_envs=$NE"
# The board's tasks may be run to measure the expert, never recorded for training: pass --exclude for data runs.
$SIM env PYTHONPATH=$PP/env_server:$PP/robolab:/rl/expert_code_v4 uv run --no-sync --project /rl/src --python 3.11 \
  /rl/expert_code_v4/robolab_expert.py --headless --cameras wrist_left_right --max-envs $NE --num-envs $NE \
  --tasks "$TASKS" --episodes $EPS --out /rl/expert/$LABEL "$@" 2>&1 \
  | grep -avE "neuraylib|material_library|Orthonormalize|^\s*$|\[Warning\]|omni\.|carb\." ; rc=${PIPESTATUS[0]}
log "exit $rc"
python3 - "$R/expert/$LABEL/summary.jsonl" <<'E'
import json, sys, collections
rows = [json.loads(l) for l in open(sys.argv[1])] if __import__('os').path.exists(sys.argv[1]) else []
eps = [r for r in rows if r.get("slot", -1) >= 0 and r.get("success") is not None]
by = collections.defaultdict(list)
for r in eps: by[r['task']].append(r)
for t, rs in sorted(by.items()):
    print(f"{t:40s} success {sum(r['success'] for r in rs)}/{len(rs)}  mean score {sum(r['score'] for r in rs)/len(rs):.2f}  steps {sum(r['steps'] for r in rs)//len(rs)}  wall {rs[0]['wall_s']}s")
for r in rows:
    if r.get("slot", 0) < 0 or r.get("skipped"): print("SKIPPED/ERROR", r.get("task"), r.get("skipped"))
if eps: print(f"TOTAL success {sum(r['success'] for r in eps)}/{len(eps)}, mean score {sum(r['score'] for r in eps)/len(eps):.3f}")
E

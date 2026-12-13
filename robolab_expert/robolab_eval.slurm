#!/usr/bin/env bash
#SBATCH --job-name=robolab-eval
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=c23g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=/hpcwork/YOUR_USER/molmobot/logs/%x-%j.out
# 2026-11-20: local RoboLab eval of our policy image on one CLAIX H100, wired as on the board: the image's server on port 8000
# (apptainer, image ENV, --cleanenv) and positronic's harness with RoboLab (Isaac Sim) in the molmo-sim container, Vulkan/lib fixes as in
# claix/robolab_probe.slurm. Usage: sbatch claix/robolab_eval.slurm <eval, e.g. .sim.robolab.banana_in_bowl> <label> [extra positronic args]
set -uo pipefail
EVAL=${1:-.sim.robolab.banana_in_bowl}; LABEL=${2:-smoke}; shift 2 || true
M=/hpcwork/YOUR_USER/molmobot; R=$M/robolab; RT=$M/router; OUT=$R/evals/${LABEL}_$(date +%m%d-%H%M); mkdir -p $OUT $R/home/.cache/positronic/robolab $R/uvtools
log(){ echo "[$(date -u +%T)] $*"; }
[ -e $R/home/.cache/positronic/robolab/src ] || ln -s /rl/src $R/home/.cache/positronic/robolab/src
# apptainer keeps the real $HOME (HOME cannot be overridden), and positronic looks for RoboLab in ~/.cache/positronic/robolab/src
mkdir -p $HOME/.cache/positronic/robolab; [ -e $HOME/.cache/positronic/robolab/src ] || ln -s /rl/src $HOME/.cache/positronic/robolab/src
# positronic's launcher needs git-lfs inside the container (the Debian image has none): static release binary in /rl/bin
mkdir -p $R/bin; [ -x $R/bin/git-lfs ] || { curl -fsSL https://github.com/git-lfs/git-lfs/releases/download/v3.5.1/git-lfs-linux-amd64-v3.5.1.tar.gz | tar -xz -C $R/bin --strip-components=1 git-lfs-3.5.1/git-lfs; }
SIM="apptainer exec --nv --cleanenv --bind $R:/rl --pwd /rl --env PATH=/rl/bin:/rl/uvbin:/usr/local/bin:/usr/bin:/bin,XDG_CACHE_HOME=/rl/home/.cache,UV_CACHE_DIR=/rl/uvcache,UV_PYTHON_INSTALL_DIR=/rl/uvpython,UV_TOOL_DIR=/rl/uvtools,UV_TOOL_BIN_DIR=/rl/uvbin,UV_LINK_MODE=copy,OMNI_KIT_ACCEPT_EULA=Y,ACCEPT_EULA=Y,VK_ICD_FILENAMES=/rl/vk/nvidia_icd.json,VK_DRIVER_FILES=/rl/vk/nvidia_icd.json,LD_LIBRARY_PATH=/rl/libs/usr/lib/x86_64-linux-gnu:/.singularity.d/libs,PYTHONUNBUFFERED=1,AUTH_TOKEN=test /work/YOUR_USER/simimg/molmo-sim.sif"
[ -x $R/uvbin/positronic ] || { log "install positronic"; $SIM uv tool install --managed-python --python 3.13 'positronic @ git+https://github.com/Positronic-Robotics/positronic' 2>&1 | tail -3; }
$SIM /rl/uvbin/positronic eval run --help 2>&1 | grep -c . ; $SIM sh -c 'git --version; git lfs version 2>&1 | head -1'
log "start policy server"
apptainer run --nv --cleanenv --no-home --writable-tmpfs --env AUTH_TOKEN=test --bind $RT/v6d/router_server.py:/opt/molmobot/router_server.py \
  --bind $RT/v6d/flux_worker.py:/opt/flux/flux_worker.py $RT/v6c-router.sif > $OUT/server.log 2>&1 &
SP=$!
for i in $(seq 1 120); do grep -q "ROUTER READY" $OUT/server.log && break; kill -0 $SP 2>/dev/null || break; sleep 10; done
grep -aE "ROUTER READY|router ERROR" $OUT/server.log | tail -3 | cut -c1-200; sleep 20
log "eval $EVAL"
$SIM timeout 5400 /rl/uvbin/positronic eval run --eval=$EVAL --policy=.authed_remote --policy.wire=websocket --policy.address.host=localhost \
  --policy.address.port=8000 --output_dir=/rl/evals/$(basename $OUT)/run "$@" > $OUT/eval.log 2>&1; rc=$?
log "eval exit $rc"; grep -avE "neuraylib|material_library|Orthonormalize|^\s*$" $OUT/eval.log | grep -aiE "success|score|subtask|episode|Traceback|Error|rror:" | tail -25 | cut -c1-220
echo "--- server:"; grep -aE "session engine|FLUX|flux " $OUT/server.log | tail -12 | cut -c1-220
kill $SP 2>/dev/null; sleep 5; find $OUT -maxdepth 3 | head -30; log done

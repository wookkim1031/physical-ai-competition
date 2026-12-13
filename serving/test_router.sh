#!/usr/bin/env bash
# Local checks of the router on our workstation.
#   bash sim/test_router.sh offline <image>                 start with --network none, wait for ROUTER READY, print the log
#   bash sim/test_router.sh eval <image> <force> <fam>...   board families through the router; force = auto|molmobot|flux
# <image> = mounted  -> the v3-gcc image (v3-f1-flow2 + gcc for torch.compile) with both engines resident at start (our workstation has 30 GB RAM, too little to park FLUX while MolmoBot loads; the 32 GB GPU holds both) and the FLUX tree, HF cache and router files bind-mounted (no build needed)
# <image> = <tag>    -> molmobot-droid:<tag>
# Logs: logs/router_<image>_<force>_<fam>.log, server log logs/router_server_<image>_<force>.log
set -uo pipefail
W=/home/johan/molmo-eval; cd $W
mode="$1"; image="$2"; shift 2
log(){ echo "[$(date -u +%H:%M:%S)] $*"; }
gpu_free_mib(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
run_router(){ # $1 name, then extra docker args
  local name="$1"; shift
  docker rm -f "$name" >/dev/null 2>&1
  # a container that just stopped can hold its GPU memory for a few seconds; both engines need ~21 GB at start
  for i in $(seq 1 60); do [ "$(gpu_free_mib)" -gt 23000 ] && break; sleep 5; done
  log "GPU free before start: $(gpu_free_mib) MiB"
  if [ "$image" = mounted ]; then
    # TEST_PARK=1: the board's start path (FLUX parked after warm-up, unparked by the router). TEST_MEM caps the
    # container's RAM so an out-of-memory kill stays inside it instead of hitting other users' processes.
    local park=${TEST_PARK:-0}
    docker run -d --name "$name" --gpus all --memory=${TEST_MEM:-20g} "$@" ${TEST_EXTRA:-} \
      -v /home/johan/flux-test:/home/johan/flux-test:ro \
      -v /home/johan/flux-test/weights/droid/variants:/opt/flux/weights/droid/variants:ro \
      -v /home/johan/.cache/huggingface/hub/models--black-forest-labs--flux-3-action-base:/opt/hf/hub/models--black-forest-labs--flux-3-action-base:ro \
      -v /home/johan/router/serve/flux_server.py:/opt/flux/flux_server.py:ro \
      -v /home/johan/router/serve/flux_worker.py:/opt/flux/flux_worker.py:ro \
      -v /home/johan/router/serve/router_server.py:/opt/molmobot/router_server.py:ro \
      -v /home/johan/router/serve/start.sh:/opt/molmobot/start.sh:ro \
      -e FLUX_PYTHON=/home/johan/flux-test/src/.venv/bin/python -e FLUX_CKPT=/opt/flux/weights/droid \
      -e FLUX_SUBFOLDER=variants/sd-fp8r -e FLUX_MAX_BATCH=1 -e FLUX_BUCKETS=1 -e FLUX_COMPILE=1 -e FLUX_OFFLOAD_TEXT=1 \
      -e FLUX_EXECUTE=32 -e FLUX_START_PARKED=$park -e ROUTER_PARK_AFTER_WARMUP=$park -e MOLMOBOT_MAX_BATCH=4 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      -e ROUTER_REQUIRE_FLUX=${TEST_REQUIRE_FLUX:-1} -e FLUX_NO_CUDAGRAPHS=${TEST_NO_CUDAGRAPHS:-1} -e ROUTER_KEEP_CPU_COPY=0 -e AUTH_TOKEN=test \
      --entrypoint bash molmobot-droid:v3-gcc /opt/molmobot/start.sh >/dev/null
  else
    docker run -d --name "$name" --gpus all "$@" -e ROUTER_KEEP_CPU_COPY=0 -e AUTH_TOKEN=test molmobot-droid:$image >/dev/null
  fi
}
wait_ready(){ # $1 container, $2 max seconds
  for i in $(seq 1 $(( $2 / 5 ))); do
    docker logs "$1" 2>&1 | grep -q "ROUTER READY" && return 0
    [ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = "true" ] || { log "container exited"; return 1; }
    sleep 5
  done; log "timeout waiting for readiness"; return 1
}
case "$mode" in
offline)
  run_router router-offline --network none
  t0=$(date +%s); wait_ready router-offline 1800; rc=$?
  log "offline start rc=$rc after $(( $(date +%s) - t0 ))s; log excerpt:"
  docker logs router-offline 2>&1 | grep -E "loaded|warm-up|ready|READY|parked|GPU now|serving|Error|error|Traceback|OutOfMemory|HTTP|exited" | tail -30 | cut -c1-220
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader; free -g | sed -n 2p
  docker rm -f router-offline >/dev/null 2>&1 ;;
eval)
  force="$1"; shift
  name=router-eval; extra=(-p 8000:8000)
  case "$force" in
    auto) ;;
    fluxonly) extra+=(-e ROUTER_FORCE=flux -e ROUTER_SKIP_MOLMOBOT=1) ;;   # FLUX path without MolmoBot (30 GB host)
    *) extra+=(-e ROUTER_FORCE=$force) ;;
  esac
  # our workstation has 30 GB RAM shared with other users: a global OOM kill on 2026-11-10 came from both engines + the sim.
  avail=$(free -g | awk "/^Mem:/{print \$7}")
  if [ "$avail" -lt 18 ]; then log "only ${avail} GB RAM available; not starting (needs 18)"; exit 1; fi
  run_router $name "${extra[@]}"
  wait_ready $name 1800 || { docker logs $name 2>&1 | tail -20; exit 1; }
  log "router $image ($force) ready"
  for fam in "$@"; do
    paths=$(python3 -c "import json;print(json.dumps(json.load(open(\"sim/episodes_board.json\"))[\"$fam\"]))")
    out="/work/evals/$fam/router-${image}-${force}_$(date +%Y%m%d-%H%M%S)"
    log "family $fam -> $out"
    bash sim/run_sim.sh eval run --eval=.sim.molmo.benchmarks "--eval.episode_paths=$paths" --eval.trial_count=1 \
      --policy=.authed_remote --policy.wire=websocket --policy.address.host=localhost --policy.address.port=8000 \
      --output_dir="$out" > "logs/router_${image}_${force}_${fam}.log" 2>&1
    log "family $fam exit $?"
    python3 - "$W/evals/$fam/$(basename $out)" <<'PY'
import json,glob,sys,collections
eps=sorted(glob.glob(sys.argv[1]+"/*/0*/static.json")); c=collections.Counter(); ok=0
for p in eps:
    s=json.load(open(p)); ok+=bool(s.get("eval.success")); c["".join(x[0] for x in s.get("molmo.exterior_sides",[]))]+=1
print(f"RESULT {sys.argv[1].split('/')[-2]} {sys.argv[1].split('/')[-1]} {ok}/{len(eps)} sides={dict(c)}")
PY
  done
  docker logs $name > "logs/router_server_${image}_${force}.log" 2>&1
  echo "engine choices: $(grep -c 'engine=molmobot' logs/router_server_${image}_${force}.log) molmobot, $(grep -c 'engine=flux' logs/router_server_${image}_${force}.log) flux; switches: $(grep -c 'GPU now serves' logs/router_server_${image}_${force}.log); errors: $(grep -c -i -E 'error|traceback' logs/router_server_${image}_${force}.log)"
  docker rm -f $name >/dev/null 2>&1 ;;
esac
log "done"

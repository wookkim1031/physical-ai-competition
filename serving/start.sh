#!/usr/bin/env bash
# Entrypoint of the router image. The router loads MolmoBot, parks it, starts the FLUX worker (its own interpreter),
# waits until the worker has answered a warm-up call, and only then answers its readiness check.
set -u
rm -f "${FLUX_WORKER_SOCKET:-/tmp/flux_worker.sock}"
cd /opt/molmobot
exec python /opt/molmobot/router_server.py

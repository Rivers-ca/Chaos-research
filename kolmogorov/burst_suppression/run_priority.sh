#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source work/campaign/env.sh
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false"
export JAX_CPU_ENABLE_ASYNC_DISPATCH=false
exec "$PYTHON" work/campaign/burst_suppression/priority_diagnostic.py

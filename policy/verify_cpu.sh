#!/usr/bin/env bash
# Ubuntu + systemd user session. Check one release under a hard memory limit.
set -euo pipefail
if [[ $# != 1 ]]; then
    echo "Usage: policy/verify_cpu.sh MODEL" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
python_bin=$(command -v "${SO101_VERIFY_PYTHON:-python}")
scope=(systemd-run --user --scope --quiet
       -p MemoryHigh=1750M -p MemoryMax=2304M -p MemorySwapMax=0 -p CPUQuota=120%)
args=(-m policy.verify_checkpoint "$1" --spot)
if [[ "$1" == VFlash ]]; then
    args=(-m policy.VFlash.test_checkpoint)
fi
exec flock -x "${XDG_RUNTIME_DIR:?}/so101-policy-verify.lock" "${scope[@]}" env \
    CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
    PYTHONPATH="$PWD:$PWD/lerobot/src${PYTHONPATH:+:$PYTHONPATH}" "$python_bin" "${args[@]}"

#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export OMNI_KIT_ACCEPT_EULA=YES
exec "${IK_PY:-../bench/.envs/sim/bin/python}" -Bu "$@"

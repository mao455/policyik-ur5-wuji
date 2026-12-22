#!/bin/bash
set -eu
cd "$(dirname "$0")"
nvidia-smi --query-gpu=timestamp,memory.used,memory.free,utilization.gpu,power.draw --format=csv -l 2 > "logs/gpu$2.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
./py run.py train --n "$1" --to "$2" "${@:3}"

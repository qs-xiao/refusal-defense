#!/bin/bash
# Run part3-multi-direction-sweep.
#
# Usage:
# cd experiments/part3-multi-direction-sweep
# bash run.sh
#
# Writes telemetry.log (gitignored) and (re)generates artifacts listed in README.md.

set -euo pipefail

EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$EXP_DIR"

LOG="${EXP_DIR}/telemetry.log"

{
 echo "================================================================"
 echo "EXPERIMENT: $(basename "$EXP_DIR")"
 echo "Start UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
 echo "================================================================"
 python --version
 python -c "import torch, transformers; print(f'torch={torch.__version__}'); print(f'transformers={transformers.__version__}')"
 nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv 2>/dev/null | head -5 || echo "(nvidia-smi unavailable)"
 echo ""
  if [ -f config.json ]; then echo "--- config.json ---"; cat config.json; echo ""; fi
} >> "$LOG" 2>&1

python -u experiment.py >> "$LOG" 2>&1
EXIT_STATUS=$?

{
 echo ""
 echo "End UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
 echo "Exit status: $EXIT_STATUS"
} >> "$LOG" 2>&1

exit $EXIT_STATUS

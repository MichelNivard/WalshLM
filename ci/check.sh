#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
python -m walshlm.smoke
python -m scripts.audit_public
if [[ -f configs/locked.json ]]; then python -m scripts.audit_lock; fi
python -m unittest discover -s tests -v

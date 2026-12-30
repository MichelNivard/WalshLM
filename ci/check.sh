#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
python -m walshlm.smoke
python -m scripts.audit_public
if [[ -f configs/locked.json ]]; then python -m scripts.audit_lock; fi
if [[ -f results/storage.csv ]]; then python -m scripts.storage_audit --verify; fi
if [[ -f results/quality-main.csv ]]; then
  python -m scripts.token_audit
  python -m scripts.quality_tables --verify
  python -m scripts.predictions --verify
  python -m paper.prediction_plot --verify
  python -m scripts.scoreboard --verify
elif [[ -d results/quality ]]; then
  python -m scripts.token_audit --partial
fi
if [[ -f results/task-scores.csv ]]; then python -m scripts.task_tables --verify; fi
if [[ -f results/chat-contrasts.csv ]]; then python -m scripts.chat_tables --verify; fi
if [[ -f results/deployment-quality.csv ]]; then python -m scripts.deployment_tables --verify; fi
for f in results/campaign/*-cost.csv; do
  if [[ -f "$f" ]]; then
    phase=${f##*/}
    python -m scripts.campaign_costs "${phase%-cost.csv}" --verify
  fi
done
python -m unittest discover -s tests -v

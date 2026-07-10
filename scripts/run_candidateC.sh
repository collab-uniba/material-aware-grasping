#!/usr/bin/env bash
# Candidate C — counterfactual material-causal grasp-hold, full neural ladder.
# Heavy GPU job: launch in tmux. Two self-contained runs (clean + noisy label);
# launch each in its own pane to run them in PARALLEL on the GPU.
#
#   pane 1 (clean, deterministic label):
#     bash scripts/run_candidateC.sh clean
#   pane 2 (noisy, realistic stochastic label -> the embedding's home turf):
#     bash scripts/run_candidateC.sh noisy
#
# Optional 5th+ args override: bash scripts/run_candidateC.sh clean 60000 25 "0 1 2"
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${1:-clean}"
MAXG="${2:-60000}"
EPOCHS="${3:-25}"
SEEDS="${4:-0 1 2}"

if [ "$MODE" = "noisy" ]; then
  TAU=2.5; OUT=outputs/candidateC_noisy
else
  TAU=0.0; OUT=outputs/candidateC_clean
fi

echo "[run_candidateC] mode=$MODE tau=$TAU max_grasps=$MAXG epochs=$EPOCHS seeds=[$SEEDS] out=$OUT"
# rebuild artifacts once (cheap, idempotent) so the label config is pinned
.venv/bin/python -m src.data.build_counterfactual_labels --fg 70 --alpha 2.5 --beta 2.5 --probe-grasps 0

.venv/bin/python -m src.experiments.run_candidateC \
  --max-grasps "$MAXG" --epochs "$EPOCHS" --seeds $SEEDS \
  --tau "$TAU" --protocol both --device cuda --out "$OUT"

echo "[run_candidateC] DONE -> $OUT/results_seeds$(echo $SEEDS | tr -d ' ').json"

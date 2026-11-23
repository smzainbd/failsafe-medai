#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
PY="${PYTHON:-.venv/bin/python}"
[[ -x "$PY" ]] || { echo "Missing executable $PY" >&2; exit 1; }

CONFIG="${1:-config.yaml}"
LOG_FILE="${RUN_LOG:-results/run_all.log}"
mkdir -p "$(dirname "$LOG_FILE")"
exec > >(tee -a "$LOG_FILE") 2>&1

export PYTHONPATH=.
export CUBLAS_WORKSPACE_CONFIG=:4096:8

echo "=== [Run Start] $(date -Iseconds) | config=$CONFIG | python=$PY ==="

echo "=== [1/6] Training runs (resumable) ==="
"$PY" src/train.py --config "$CONFIG"

echo "=== [2/6] Evaluating calibration, selective abstention, ensemble & conformal risk ==="
"$PY" src/evaluate_safety.py --config "$CONFIG"

echo "=== [3/6] Running GPU acquisition-hazard stress tests ==="
"$PY" src/stress_test.py --config "$CONFIG"

echo "=== [4/6] Generating 4 publication-ready figures ==="
"$PY" src/make_figures.py --config "$CONFIG"

echo "=== [5/6] Exporting CHAPTER_HANDOFF_REPORT.md & all_metrics.json ==="
"$PY" src/export_handoff.py --config "$CONFIG"

echo "=== [6/6] Running pipeline plumbing & schema check ==="
"$PY" src/verify_completion.py --config "$CONFIG"

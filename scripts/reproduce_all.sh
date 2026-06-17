#!/usr/bin/env bash
# Reproduce every VoiceAgentGuard experiment end to end (no API keys needed).
# Usage:  bash scripts/reproduce_all.sh
set -e

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Pick a Python 3 interpreter. Honour $PYTHON, else prefer python3, then python.
# (On macOS bare `python` is often still Python 2.7, which can't parse these
# scripts, so we must not default to it blindly.)
if [ -n "$PYTHON" ]; then
  PY="$PYTHON"
elif command -v python3 >/dev/null 2>&1; then
  PY="python3"
else
  PY="python"
fi

# Fail early with a clear message if it is not Python >= 3.10.
if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
  echo "ERROR: '$PY' is not Python 3.10+. Found:" >&2
  "$PY" --version >&2 || true
  echo "Install Python 3.10+ and re-run, e.g.:  PYTHON=python3 bash scripts/reproduce_all.sh" >&2
  exit 1
fi
echo "Using interpreter: $("$PY" --version 2>&1)  ($PY)"

run() {
  echo
  echo "=================================================================="
  echo ">>> $*"
  echo "=================================================================="
  "$PY" "$@"
}

run "$HERE/00_smoke_test.py"
run "$HERE/01_single_call.py" --domain retail  --outcome complete
run "$HERE/01_single_call.py" --domain airline --outcome handoff
run "$HERE/01_single_call.py" --domain telecom --outcome block
run "$HERE/02_run_benchmark.py"
run "$HERE/03_run_ablations.py"
run "$HERE/04_run_stress.py"
run "$HERE/05_run_replay.py"
run "$HERE/06_make_figures.py"
run "$HERE/07_ablation_stress.py"
run "$HERE/08_perturbation_breakdown.py"
run "$HERE/09_generate_tasks.py"
run "$HERE/10_power_benchmark.py"

# Steps 11-16 are intentionally not run here:
#   11, 12  require an external tau2-bench checkout (--tau2-dir)
#   14, 16  require live speech-provider API keys
#   13, 15  are interactive utilities (trace audit / human-label sampling)
# See the README for how to run them.

echo
echo "All steps complete. Traces and summaries are under results/."
echo "Figures were (re)generated under docs/figures/."

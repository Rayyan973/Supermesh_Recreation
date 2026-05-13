#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="$SCRIPT_DIR/build"
RESULTS_DIR="$SCRIPT_DIR/results"
BINARY="$BUILD_DIR/bin/tacos"
JOBS=4

usage() {
  cat <<'EOF'
Usage: ./generate_required_results.sh [--jobs N]

Options:
  --jobs N   Maximum number of parallel TACOS processes (default: 4)
  -h, --help Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --jobs)
      if [[ $# -lt 2 ]]; then
        echo "[generate_required_results] ERROR: --jobs requires a value" >&2
        exit 1
      fi
      JOBS="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[generate_required_results] ERROR: Unknown argument '$1'" >&2
      usage
      exit 1
      ;;
  esac
done

if ! [[ "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
  echo "[generate_required_results] ERROR: --jobs must be a positive integer" >&2
  exit 1
fi

mkdir -p "$RESULTS_DIR"

echo "[generate_required_results] Compiling TACOS..."
"$SCRIPT_DIR/tacos.sh" --compile

if [[ ! -x "$BINARY" ]]; then
  echo "[generate_required_results] ERROR: TACOS binary not found at $BINARY" >&2
  exit 1
fi

declare -a TARGETS=(
  "mesh 9"
  "mesh 16"
  "mesh 25"
  "mesh 36"
  "mesh 49"
  "mesh 64"
  "mesh 81"
  "mesh 100"
  "mesh 121"
  "mesh 144"
  "mesh 169"
  "mesh 196"
  "mesh 225"
  "mesh 256"

  "sm_bi 9"
  "sm_bi 16"
  "sm_bi 25"
  "sm_bi 36"
  "sm_bi 49"
  "sm_bi 64"
  "sm_bi 81"
  "sm_bi 100"
  "sm_bi 121"
  "sm_bi 144"
  "sm_bi 169"
  "sm_bi 196"
  "sm_bi 225"
  "sm_bi 256"

  "sm_alter 9"
  "sm_alter 16"
  "sm_alter 25"
  "sm_alter 36"
  "sm_alter 49"
  "sm_alter 64"
  "sm_alter 81"
  "sm_alter 100"
  "sm_alter 121"
  "sm_alter 144"
  "sm_alter 169"
  "sm_alter 196"
  "sm_alter 225"
  "sm_alter 256"

  "folded_torus 64"
  "cmesh 16"
  "butterfly 16"
  "kite 16"
  "kite_medium 16"
  "partial_sm_bi 16"
  "partial_sm_alter 16"
)

echo "[generate_required_results] Running ${#TARGETS[@]} TACOS jobs with max parallelism=$JOBS..."
pushd "$SCRIPT_DIR" >/dev/null
active=0
for job in "${TARGETS[@]}"; do
  topology="${job%% *}"
  nodes="${job##* }"
  out_file="$RESULTS_DIR/tacos_${nodes}_${topology}.txt"
  if [[ -s "$out_file" ]]; then
    echo "[skip] $out_file already exists"
    continue
  fi

  echo "[run ] topology=$topology nodes=$nodes"
  "$BINARY" --topology "$topology" --nodes "$nodes" --verbose 0 &
  active=$((active + 1))
  if (( active >= JOBS )); then
    wait -n
    active=$((active - 1))
  fi
done
wait
popd >/dev/null

echo "[generate_required_results] Done."

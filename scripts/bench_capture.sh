#!/usr/bin/env bash
# bench_capture.sh, capture a single LLM-endpoint bench run with provenance.
#
# Wraps scripts/bench_llm_endpoint.py --json and decorates the output
# with git_sha, gpu, and an ISO timestamp so the resulting JSON is a
# stand-alone reproducibility record. The README footnote points at
# files written by this script.
#
# Usage:
#   ./scripts/bench_capture.sh                       # writes bench/<date>-<host>.json
#   ./scripts/bench_capture.sh bench/my-run.json     # explicit path
#
# Prereqs:
#   - llama-server must already be listening on $LLAMA_HOST:$LLAMA_PORT
#     (see scripts/start_llm_server.sh).
#   - jq must be on PATH.
#   - nvidia-smi optional; recorded as "no-gpu" if absent.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

out="${1:-bench/$(date -I)-$(hostname).json}"
mkdir -p "$(dirname "$out")"

git_sha=$(git rev-parse HEAD)
gpu=$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null | head -1 || echo "no-gpu")

./scripts/bench_llm_endpoint.py --json | jq \
    --arg sha "$git_sha" \
    --arg gpu "$gpu" \
    '. + { git_sha: $sha, gpu: $gpu, captured: (now | strftime("%Y-%m-%dT%H:%M:%SZ")) }' \
    > "$out"

echo "Wrote $out"

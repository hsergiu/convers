#!/usr/bin/env bash
# bench_capture.sh, capture a single LLM-endpoint bench run with provenance.
#
# Wraps scripts/bench_llm_endpoint.py and decorates its JSON output with
# git_sha, gpu, and an ISO timestamp so the resulting file is a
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
#   - python3 on PATH (already required by the project).
#   - nvidia-smi optional; recorded as "no-gpu" if absent.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

out="${1:-bench/$(date -I)-$(hostname).json}"
mkdir -p "$(dirname "$out")"

git_sha=$(git rev-parse HEAD)
gpu=$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null | head -1 || echo "no-gpu")

# bench_llm_endpoint.py writes its JSON to a path passed via --json and
# also prints human-readable progress to stdout. Capture the JSON in a
# temp file, decorate, then write to the destination.
tmp=$(mktemp -t bench_capture.XXXXXX.json)
trap 'rm -f "$tmp"' EXIT

./scripts/bench_llm_endpoint.py --json "$tmp"

GIT_SHA="$git_sha" GPU="$gpu" RAW_PATH="$tmp" python3 - > "$out" <<'PY'
import datetime, json, os, sys

with open(os.environ["RAW_PATH"]) as f:
    data = json.load(f)
data["git_sha"] = os.environ["GIT_SHA"]
data["gpu"] = os.environ["GPU"]
data["captured"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
json.dump(data, sys.stdout, indent=2)
sys.stdout.write("\n")
PY

echo "Wrote $out"

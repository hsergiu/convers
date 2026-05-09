#!/usr/bin/env bash
# start_llm_server.sh — launch the local LLM backend convers connects to.
#
# Wraps the standalone llama.cpp ``llama-server`` (C++) with the convers
# defaults: Qwen3-30B-A3B-Instruct-2507 Q4_K_M and ``--n-cpu-moe 48`` so all
# 48 layers' MoE expert tensors live in CPU RAM (~13 GB), keeping GPU
# residency under 4 GB and leaving room for XTTS+Whisper on a 12 GB card.
#
# Override defaults via environment variables (no flags — easier to wrap
# in systemd, supervisord, tmux panes):
#
#   LLAMA_SERVER_BIN  path to the llama-server binary
#                     (default: ~/llama.cpp/build/bin/llama-server)
#   LLAMA_MODEL_PATH  path to the GGUF file
#                     (default: ~/models/qwen3-30b-a3b-instruct-2507-gguf/
#                              Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf)
#   LLAMA_HOST        bind address                       (default: 127.0.0.1)
#   LLAMA_PORT        port                                (default: 8080)
#   LLAMA_N_CTX       context size                        (default: 16384)
#   LLAMA_CPU_MOE     experts on CPU; lower = more on GPU (default: 48)
#   LLAMA_CONDA_ENV   conda env whose lib/ holds libcudart/libstdc++ for
#                     this binary; set empty to skip            (default: llama)
#   LLAMA_EXTRA_ARGS  pass-through extra flags to llama-server  (default: "")
#                     LIMITATION: word-split on whitespace, so values
#                     containing spaces won't quote correctly. For multi-word
#                     args, edit the exec line at the bottom of this script
#                     instead.
#
# Quits with Ctrl-C; for production lifecycle wrap this in a systemd user
# unit (planned in tasks #6).

set -euo pipefail

LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-$HOME/llama.cpp/build/bin/llama-server}"
LLAMA_MODEL_PATH="${LLAMA_MODEL_PATH:-$HOME/models/qwen3-30b-a3b-instruct-2507-gguf/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf}"
LLAMA_HOST="${LLAMA_HOST:-127.0.0.1}"
LLAMA_PORT="${LLAMA_PORT:-8080}"
LLAMA_N_CTX="${LLAMA_N_CTX:-16384}"
LLAMA_CPU_MOE="${LLAMA_CPU_MOE:-48}"
LLAMA_CONDA_ENV="${LLAMA_CONDA_ENV:-llama}"
LLAMA_EXTRA_ARGS="${LLAMA_EXTRA_ARGS:-}"

if [ ! -x "$LLAMA_SERVER_BIN" ]; then
    echo "ERROR: llama-server binary not found at: $LLAMA_SERVER_BIN" >&2
    echo "       Build it (see INSTALL.md §7.1) or set LLAMA_SERVER_BIN." >&2
    exit 1
fi

if [ ! -f "$LLAMA_MODEL_PATH" ]; then
    echo "ERROR: GGUF model not found at: $LLAMA_MODEL_PATH" >&2
    echo "       Pull it via:" >&2
    echo "         hf download unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF \\" >&2
    echo "             Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf \\" >&2
    echo "             --local-dir $(dirname "$LLAMA_MODEL_PATH")" >&2
    echo "       Or set LLAMA_MODEL_PATH to a different GGUF." >&2
    exit 1
fi

# Make CUDA + libstdc++ from the build env discoverable for the dynamic
# linker. We don't fully activate conda (slow, pollutes PATH) — just
# prepend the env's lib/ so libcudart.so.12 and libstdc++.so.6 resolve.
if [ -n "$LLAMA_CONDA_ENV" ] && [ -d "$HOME/miniconda3/envs/$LLAMA_CONDA_ENV/lib" ]; then
    export LD_LIBRARY_PATH="$HOME/miniconda3/envs/$LLAMA_CONDA_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

echo "🦙 starting llama-server"
echo "    bin     : $LLAMA_SERVER_BIN"
echo "    model   : $LLAMA_MODEL_PATH"
echo "    listen  : $LLAMA_HOST:$LLAMA_PORT"
echo "    n_ctx   : $LLAMA_N_CTX"
echo "    cpu_moe : $LLAMA_CPU_MOE  (all $LLAMA_CPU_MOE layers' experts on CPU RAM)"
[ -n "$LLAMA_EXTRA_ARGS" ] && echo "    extra   : $LLAMA_EXTRA_ARGS"
echo

# shellcheck disable=SC2086
# ``--jinja`` enables the GGUF-embedded chat template, which is what
# Qwen3 needs to render tool-call definitions and parse tool-result
# messages correctly. Without it llama-server falls back to a generic
# OpenAI template that drops the tool block; the agent's
# ``llamacpp_openai`` provider then keeps ``supports_tools=False`` as
# a safety gate and the registry never registers web_search.
#
# ``--cache-reuse 256``: enables KV-cache reuse via shift when a new
# request's prefix shares ≥ 256 tokens with the cached one. Combined
# with ``cache_prompt: true`` in the OpenAI-compat ``extra_payload``,
# turns the persona system prompt into a stable cached prefix —
# saves ~80–180 ms TFFT every turn AFTER turn 1. Verified the flag
# exists in modern llama.cpp builds; the binary listed in this
# script's docstring should support it. Older builds will print
# "unknown option" and refuse to start, which is loud.
#
# ``--keep -1``: keeps the entire system-prompt token range pinned
# in the KV cache. Without this, a long-running session whose
# rolling memory grows past ``n_ctx`` evicts the persona prefix
# from cache and re-pays the prefill on the next turn —
# undermining ``--cache-reuse``.
exec "$LLAMA_SERVER_BIN" \
    -m "$LLAMA_MODEL_PATH" \
    --n-cpu-moe "$LLAMA_CPU_MOE" \
    -ngl 999 \
    -c "$LLAMA_N_CTX" \
    --host "$LLAMA_HOST" \
    --port "$LLAMA_PORT" \
    --jinja \
    --cache-reuse 256 \
    --keep -1 \
    $LLAMA_EXTRA_ARGS

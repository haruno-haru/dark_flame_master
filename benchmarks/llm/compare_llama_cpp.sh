#!/usr/bin/env bash
set -euo pipefail

# Official llama.cpp (llama-bench) Metal FlashAttention Qwen3 Q4_K_M benchmark.
# Usage:
#   ./compare_llama_cpp.sh [8b|14b|32b|all] [--runs 3] [--model-dir /path/to/dir]

LLAMA_BENCH="${LLAMA_BENCH:-$(command -v llama-bench || true)}"
if [[ -z "${LLAMA_BENCH}" || ! -x "${LLAMA_BENCH}" ]]; then
  echo "error: llama-bench not found in PATH (set LLAMA_BENCH=/path/to/llama-bench)" >&2
  exit 1
fi

MODELS="all"
RUNS=3
MODEL_DIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    8b|14b|32b|all)
      MODELS="$1"
      shift
      ;;
    --model)
      if [[ $# -lt 2 ]]; then
        echo "error: --model requires a value (8b|14b|32b|all)" >&2
        exit 1
      fi
      MODELS="$2"
      shift 2
      ;;
    --runs)
      if [[ $# -lt 2 ]]; then
        echo "error: --runs requires a positive integer" >&2
        exit 1
      fi
      RUNS="$2"
      shift 2
      ;;
    --model-dir)
      if [[ $# -lt 2 ]]; then
        echo "error: --model-dir requires a path" >&2
        exit 1
      fi
      MODEL_DIR="$2"
      shift 2
      ;;
    *)
      echo "usage: $0 [8b|14b|32b|all] [--runs N] [--model-dir PATH]" >&2
      exit 1
      ;;
  esac
done

case "${MODELS}" in
  8b|14b|32b|all) ;;
  *)
    echo "error: unsupported --model '${MODELS}'; expected 8b, 14b, 32b, or all" >&2
    exit 1
    ;;
esac

if ! [[ "${RUNS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "error: --runs must be a positive integer, got '${RUNS}'" >&2
  exit 1
fi

if [[ -n "${MODEL_DIR}" && -f "${MODEL_DIR}" && "${MODELS}" == "all" ]]; then
  echo "error: --model-dir points to a single GGUF file; pass an explicit model size (8b|14b|32b)" >&2
  exit 1
fi

hf_hub_cache() {
  if [[ -n "${HF_HUB_CACHE:-}" ]]; then
    echo "${HF_HUB_CACHE}"
  elif [[ -n "${HF_HOME:-}" ]]; then
    echo "${HF_HOME}/hub"
  else
    echo "${HOME}/.cache/huggingface/hub"
  fi
}

resolve_gguf() {
  local size="$1"
  local upper
  upper="$(echo "${size}" | tr '[:lower:]' '[:upper:]')"
  local fname="Qwen3-${upper}-Q4_K_M.gguf"

  if [[ -n "${MODEL_DIR}" ]]; then
    if [[ -f "${MODEL_DIR}/${fname}" ]]; then
      echo "${MODEL_DIR}/${fname}"
      return 0
    elif [[ -f "${MODEL_DIR}" ]]; then
      echo "${MODEL_DIR}"
      return 0
    else
      echo "error: ${fname} not found in --model-dir '${MODEL_DIR}'" >&2
      return 1
    fi
  fi

  local hub
  hub="$(hf_hub_cache)"
  local repo_dir="${hub}/models--Qwen--Qwen3-${upper}-GGUF"
  local ref_file="${repo_dir}/refs/main"
  local snaps_dir="${repo_dir}/snapshots"

  if [[ -f "${ref_file}" ]]; then
    local rev
    rev="$(tr -d '[:space:]' < "${ref_file}")"
    if [[ -f "${snaps_dir}/${rev}/${fname}" ]]; then
      echo "${snaps_dir}/${rev}/${fname}"
      return 0
    fi
  fi

  local found
  found="$(find "${snaps_dir}" -maxdepth 2 -name "${fname}" 2>/dev/null | sort | tail -n 1 || true)"
  if [[ -z "${found}" ]]; then
    echo "error: ${fname} not found under ${repo_dir}" >&2
    return 1
  fi
  echo "${found}"
}

echo "======================================================================"
echo "llama.cpp llama-bench (Metal + FlashAttention -fa 1, pp128/pp512, tg128 d=0 & d=128)"
echo "======================================================================"
("${LLAMA_BENCH}" --version 2>&1 || true) | tail -n 5
echo "Flags         : -fa 1 -r ${RUNS} | prefill (-p 128,512 -n 0) + decode (-p 0 -n 128 -d 0,128)"
echo "Note          : llama-bench reports mean +/- stddev on GGUF Q4_K_M (~4.85 bpw)"

if [[ "${MODELS}" == "all" ]]; then
  LIST=(8b 14b 32b)
else
  LIST=("${MODELS}")
fi

for sz in "${LIST[@]}"; do
  gguf_path="$(resolve_gguf "${sz}")"
  fsize_gb="$(python3 -c 'import os, sys; print(f"{os.path.getsize(sys.argv[1])/1e9:.2f}")' "${gguf_path}")"
  echo ""
  echo "--- Qwen3-$(echo "${sz}" | tr '[:lower:]' '[:upper:]') Q4_K_M (${fsize_gb} GB) ---"
  "${LLAMA_BENCH}" -m "${gguf_path}" -fa 1 -p 128,512 -n 0 -r "${RUNS}"
  "${LLAMA_BENCH}" -m "${gguf_path}" -fa 1 -p 0 -n 128 -d 0,128 -r "${RUNS}"
done

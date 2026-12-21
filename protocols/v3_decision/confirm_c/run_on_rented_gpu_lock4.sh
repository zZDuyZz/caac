#!/usr/bin/env bash
# Lock 4 on a rented Linux GPU box. Needs 1 GPU of 48 GB+ (default seq; par is optional and needs 2 GPUs).
# From the repository root:  HF_TOKEN=hf_xxx bash protocols/v3_decision/confirm_c/run_on_rented_gpu_lock4.sh [par|seq]
# Writes lock4_out/ and lock4_results.tgz. Safe to rerun after an interruption (same mode).
set -euo pipefail
: "${HF_TOKEN:?set HF_TOKEN}"
export HF_HOME=${HF_HOME:-$PWD/.hf_cache} HF_TOKEN
command -v uv >/dev/null || python3 -m pip install -q --break-system-packages uv
[ -x .venv/bin/python ] || uv venv -p 3.12 .venv
. .venv/bin/activate
uv pip install "vllm==0.32.0" --torch-backend=auto || uv pip install "vllm==0.32.0"
uv pip install datasets math-verify==0.9.0 huggingface_hub
uv pip install -e .
{ python --version; uv pip freeze | grep -iE "^(vllm|torch|transformers|datasets|math-verify|huggingface|triton)"; } > lock4_env.txt
nvidia-smi --query-gpu=index,name,memory.total --format=csv >> lock4_env.txt
git rev-parse HEAD >> lock4_env.txt 2>/dev/null || true
git describe --tags --exact-match 2>/dev/null >> lock4_env.txt || echo "WARNING: no tag on this commit" | tee -a lock4_env.txt
bash protocols/v3_decision/confirm_c/run_gen_lock4.sh lock4_out "${1:-seq}"
rm -rf lock4_out/cache_qs lock4_out/cache_qb
tar czf lock4_results.tgz lock4_out lock4_env.txt && ls -la lock4_results.tgz && echo DONE

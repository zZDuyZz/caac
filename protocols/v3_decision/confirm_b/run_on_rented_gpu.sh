#!/usr/bin/env bash
# Study B on a rented Linux GPU box (48 GB+, e.g. A6000/L40S; phi-4 bf16 is about 29 GB).
# Run from the repository root:  HF_TOKEN=hf_xxx bash protocols/v3_decision/confirm_b/run_on_rented_gpu.sh
# HF_TOKEN: any read token (the Phi models are MIT, not gated). Writes studyb_out/ and studyb_results.tgz.
set -euo pipefail
: "${HF_TOKEN:?set HF_TOKEN}"
export HF_HOME=${HF_HOME:-$PWD/.hf_cache} HF_TOKEN
command -v uv >/dev/null || python3 -m pip install -q --break-system-packages uv
[ -x .venv/bin/python ] || uv venv -p 3.12 .venv
. .venv/bin/activate
uv pip install "vllm==0.32.0" --torch-backend=auto || uv pip install "vllm==0.32.0"
uv pip install datasets math-verify==0.9.0 huggingface_hub
uv pip install -e .
{ python --version; uv pip freeze | grep -iE "^(vllm|torch|transformers|datasets|math-verify|huggingface|triton)"; } > studyb_env.txt
nvidia-smi --query-gpu=name,memory.total --format=csv >> studyb_env.txt
B=protocols/v3_decision/confirm_b
bash $B/run_gen.sh microsoft/Phi-4-mini-instruct microsoft/phi-4 studyb_out/phi
tar czf studyb_results.tgz studyb_out studyb_env.txt && ls -la studyb_results.tgz && echo DONE

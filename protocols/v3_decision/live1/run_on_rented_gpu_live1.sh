#!/usr/bin/env bash
# Live run of the certified Lock 4 policy. Needs ONE GPU with 80 GB or more (H200, H100 80GB, A100 80GB).
# From the repository root, at tag live1-freeze:
#   read -rsp "HF token: " HF_TOKEN; export HF_TOKEN
#   bash protocols/v3_decision/live1/run_on_rented_gpu_live1.sh
# Writes live1_results.tgz. Safe to rerun after an interruption.
set -euo pipefail
: "${HF_TOKEN:?set HF_TOKEN}"
H=protocols/v3_decision/live1
[ -f "$H/HASHES.txt" ] || { echo "run this from the repository root"; exit 1; }
sha256sum -c "$H/HASHES.txt"
TAG=$(git tag --points-at HEAD | grep -x live1-freeze || true)
[ "$TAG" = live1-freeze ] || { echo "This commit does not carry the tag live1-freeze. Stop."; exit 1; }
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
[ "$MEM" -ge 79000 ] || { echo "GPU has $MEM MiB, 80 GB needed. Stop."; exit 1; }

export HF_HOME=${HF_HOME:-$PWD/.hf_cache}
command -v uv >/dev/null || python3 -m pip install -q --break-system-packages uv || python3 -m pip install -q uv
[ -x .venv/bin/python ] || uv venv -p 3.12 .venv
. .venv/bin/activate
uv pip install "vllm==0.32.0" --torch-backend=auto || uv pip install "vllm==0.32.0"
uv pip install datasets math-verify==0.9.0 huggingface_hub aiohttp
uv pip install -e .
export PYTHONPATH=src:.:$H CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0
O=live1_out; mkdir -p $O/logs

python - > $O/models.json <<'P'
import json
from huggingface_hub import HfApi, snapshot_download
out = {}
for m in ("microsoft/Phi-4-mini-instruct", "microsoft/phi-4"):
    sha = HfApi().model_info(m).sha
    snapshot_download(m, revision=sha, ignore_patterns=["*.gguf", "*.onnx", "original/*"])
    out[m] = sha
print(json.dumps(out, indent=1))
P
{ python --version; uv pip freeze | grep -iE "^(vllm|torch|transformers|datasets|math-verify|huggingface|aiohttp)"
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
  git rev-parse HEAD; git tag --points-at HEAD; date -u; } > $O/env.txt

[ -s $O/prompts_gate.jsonl ] || python $H/prepare_live1.py $H/qids_gate_lock4_200.txt $O/prompts_gate.jsonl
[ -s $O/prompts_live.jsonl ] || python $H/prepare_live1.py $H/qids_live1_gsm8k_train_3973.txt $O/prompts_live.jsonl

PIDS=()
stop() { kill "${PIDS[@]}" 2>/dev/null || true; wait 2>/dev/null || true; }
trap stop EXIT
serve() {   # name model port memory-fraction
  # --generation-config stays at its default (auto): it carries the stop tokens, as in Lock 4.
  # All sampling values are sent with each request, so none is taken from that file.
  vllm serve "$2" --host 127.0.0.1 --port "$3" --gpu-memory-utilization "$4" --max-model-len 10240 \
    --no-enable-prefix-caching --seed 0 > "$O/logs/$1.log" 2>&1 &
  local pid=$!; PIDS+=("$pid")
  for _ in $(seq 360); do
    curl -sf "http://127.0.0.1:$3/health" >/dev/null && { echo "$1 is up"; return 0; }
    kill -0 "$pid" 2>/dev/null || { echo "$1 stopped while starting:"; tail -40 "$O/logs/$1.log"; exit 1; }
    sleep 5
  done
  echo "$1 did not start in 30 minutes"; tail -40 "$O/logs/$1.log"; exit 1
}
serve big microsoft/phi-4 8002 0.58
serve small microsoft/Phi-4-mini-instruct 8001 0.28
nvidia-smi --query-gpu=timestamp,utilization.gpu,power.draw,memory.used --format=csv -l 2 > $O/gpu_log.csv 2>/dev/null &
PIDS+=($!)

python $H/run_live1.py gate $O/prompts_gate.jsonl $H/gate_ref.json $O      # stops here if Lock 4 is not reproduced
python $H/run_live1.py main $O/prompts_live.jsonl $O
[ -s $O/latency.jsonl ] || python $H/run_live1.py latency $O/prompts_gate.jsonl $O
stop; trap - EXIT
wc -l $O/*.jsonl
tar czf live1_results.tgz $O && ls -la live1_results.tgz
python $H/analyze_live1.py $O $H/qids_live1_gsm8k_train_3973.txt live1_result.json
tar czf live1_results.tgz $O live1_result.json && echo "DONE: download live1_results.tgz"

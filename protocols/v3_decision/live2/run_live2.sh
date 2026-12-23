#!/usr/bin/env bash
# Live run 2, about one hour on the GPU that ran live run 1. From the repository root, after the pilot has finished:
#   bash protocols/v3_decision/live2/run_live2.sh
# Needs live1_out/ and .venv of live run 1. Safe to rerun after an interruption. Writes live2_results.tgz.
set -euo pipefail
H=protocols/v3_decision/live2; I=live1_out; O=live2_out; mkdir -p $O/logs
[ -f $H/HASHES.txt ] || { echo "run this from the repository root"; exit 1; }
sha256sum -c $H/HASHES.txt
[ -s $I/prompts_live.jsonl ] && [ -s $I/models.json ] || { echo "live1_out of live run 1 is missing here"; exit 1; }
[ "$(wc -l < $I/prompts_live.jsonl)" = 3973 ] || { echo "prompts_live.jsonl is not the live run's file"; exit 1; }
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
[ "$FREE" -ge 125000 ] || { echo "only $FREE MiB of GPU memory is free: another run is still using the GPU. Stop."; exit 1; }
. .venv/bin/activate
export HF_HOME=$PWD/.hf_cache PYTHONPATH=src:.:protocols/v3_decision/live1:$H CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0
PIDS=()
stop() { kill "${PIDS[@]}" 2>/dev/null || true; wait 2>/dev/null || true; }
trap stop EXIT
serve() {   # name model port memory-fraction, as in live run 1, at the same model revision
  local rev; rev=$(python -c "import json,sys; print(json.load(open('$I/models.json'))[sys.argv[1]])" "$2")
  vllm serve "$2" --revision "$rev" --tokenizer-revision "$rev" --host 127.0.0.1 --port "$3" \
    --gpu-memory-utilization "$4" --max-model-len 10240 --no-enable-prefix-caching --seed 0 > "$O/logs/$1.log" 2>&1 &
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
( while :; do echo "$(date +%s.%N),$(nvidia-smi --query-gpu=power.draw,utilization.gpu --format=csv,noheader)"; sleep 1; done ) >> $O/power.csv 2>/dev/null &
PIDS+=($!)
{ nproc; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; git rev-parse HEAD; date -u; } >> $O/env.txt
python $H/run_live2.py gate $I/prompts_gate.jsonl $H/gate_ref2.json $O      # stops here if the scores differ from Lock 4
python $H/run_live2.py main $I/prompts_live.jsonl $O
stop; trap - EXIT
tar czf live2_results.tgz $O
python $H/analyze_live2.py $O protocols/v3_decision/live1/qids_live1_gsm8k_train_3973.txt $O/live2_result.json | tee $O/summary.txt
tar czf live2_results.tgz $O && echo "DONE: download live2_results.tgz"

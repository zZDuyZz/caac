#!/usr/bin/env bash
# Lock 7 (about 1 h 30 on one H200, more if the two models must be downloaded again). From the repository root:
#   bash protocols/v3_decision/lock7/run_lock7.sh
# Needs the .venv of the earlier runs. No token is needed: both models are open. Safe to rerun after an interruption.
# Writes lock7_results.tgz.
set -euo pipefail
V=protocols/v3_decision; H=$V/lock7; Q=$V/lock7_pilot; O=lock7_out; mkdir -p $O/logs $O/warm
[ -f $H/HASHES.txt ] || { echo "run this from the repository root"; exit 1; }
sha256sum -c $H/HASHES.txt
[ -x .venv/bin/python ] || { echo "no .venv here: run this on the machine of the pilot"; exit 1; }
. .venv/bin/activate
export HF_HOME=$PWD/.hf_cache_l7 PYTHONPATH=src:.:$Q CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 TOKENIZERS_PARALLELISM=false
missing() { ! { [ -f "$O/$1.block0.json" ] && [ -f "$O/$1.block1.json" ] && [ -f "$O/$1.block2.json" ] && [ -f "$O/$1.block3.json" ]; }; }
if missing small || missing big; then
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ "$FREE" -ge 125000 ] || { echo "only $FREE MiB of GPU memory is free: another run is still using the GPU. Stop."; exit 1; }
fi
{ python --version; uv pip freeze | grep -iE "^(vllm|torch|transformers|datasets|huggingface)" || true; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; git rev-parse HEAD; date -u; } >> $O/env.txt
REV=$(python -c "import json; print(json.load(open('$H/lock7.json'))['dataset']['revision'])")
[ -s $O/data.json ] || python $Q/prepare7.py $Q/qids_confirm_9077.txt $O "$REV"
[ -s $O/warm/data.json ] || python $Q/prepare7.py $Q/qids_pilot_1000.txt $O/warm "$REV"
( while :; do echo "$(date +%s.%N),$(nvidia-smi --query-gpu=power.draw,utilization.gpu --format=csv,noheader)"; sleep 1; done ) >> $O/power.csv 2>/dev/null &
LOG=$!; trap 'kill $LOG 2>/dev/null || true' EXIT
for t in small big; do
  missing $t || { echo "$t is complete"; continue; }
  DIR=$(python -c "import json; print('models--' + json.load(open('$H/lock7.json'))['$t']['model'].replace('/', '--'))")
  GB=$(df --output=avail -BG . | tail -1 | tr -dc 0-9)
  if [ ! -d "$HF_HOME/hub/$DIR" ] && [ "$GB" -lt 90 ]; then
    echo "$GB GB free: removing the other models that the pilot or this run downloaded"
    for d in "$HF_HOME"/hub/models--*; do [ "$(basename "$d")" = "$DIR" ] || rm -rf "$d"; done
  fi
  echo "== $t: load, warm up and generate four blocks (several minutes without output) =="
  python $H/generate_lock7.py $t $O 2>&1 | tee -a $O/logs/$t.log | grep -vE "it/s|Processed prompts|Rendering prompts" || true
  if missing $t; then echo "$t is NOT complete, see $O/logs/$t.log. Run the same command again."; exit 1; fi
done
kill $LOG 2>/dev/null || true
tar czf lock7_results.tgz $O
python $H/analyze_lock7.py $O $O/lock7_result.json | tee $O/summary.txt
tar czf lock7_results.tgz $O && echo "DONE: download lock7_results.tgz"

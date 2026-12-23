#!/usr/bin/env bash
# Pilot for Lock 7. One GPU with 140 GB (H200) and 110 GB of free disk. Run from the repository root:
#   bash protocols/v3_decision/lock7_pilot/run_pilot7.sh
# Safe to rerun after an interruption. Writes lock7_pilot.tgz.
set -euo pipefail
: "${HF_TOKEN:?set HF_TOKEN}"
H=protocols/v3_decision/lock7_pilot; O=lock7_pilot_out; mkdir -p $O/logs
[ -f $H/common7.py ] || { echo "run this from the repository root"; exit 1; }
[ -x .venv/bin/python ] || { echo "no .venv here: run the live script first"; exit 1; }
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
[ "$FREE" -ge 125000 ] || { echo "only $FREE MiB of GPU memory is free: another run is still using the GPU. Stop."; exit 1; }
. .venv/bin/activate
export HF_HOME=$PWD/.hf_cache_l7 PYTHONPATH=src:.:$H CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 TOKENIZERS_PARALLELISM=false
{ python --version; uv pip freeze | grep -iE "^(vllm|torch|transformers|datasets|huggingface)" || true; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; date -u; } > $O/env.txt
[ -s $O/gold.json ] || python $H/prepare7.py $H/qids_pilot_1000.txt $O
FAILED=""
for t in g_moe g_big q_moe q_big g_e4b; do
  GB=$(df --output=avail -BG . | tail -1 | tr -dc 0-9)
  if [ "$GB" -lt 90 ]; then echo "$GB GB free: removing the model files this pilot downloaded earlier"; rm -rf "$HF_HOME/hub"/models--*; fi
  echo "== $t: download, load and generate (several minutes without output) =="
  python $H/generate7.py $t $O 2>&1 | tee -a $O/logs/$t.log | grep -vE "it/s|Processed prompts" || { echo "$t FAILED, see $O/logs/$t.log"; FAILED="$FAILED $t"; }
done
python $H/analyze7_pilot.py $O 9077 | tee $O/summary.txt
tar czf lock7_pilot.tgz $O
[ -z "$FAILED" ] && echo "DONE: download lock7_pilot.tgz" || echo "NOT COMPLETE:$FAILED. Send lock7_pilot.tgz anyway."

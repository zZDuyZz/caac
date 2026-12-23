#!/usr/bin/env bash
# After Lock 7 is complete, on the same machine (about 15 minutes). From the repository root:
#   bash protocols/v3_decision/lock7_esc/run_esc.sh
# Writes lock7_esc_results.tgz.
set -euo pipefail
V=protocols/v3_decision; H=$V/lock7_esc; Q=$V/lock7_pilot; O=lock7_out
[ -f $H/HASHES.txt ] || { echo "run this from the repository root"; exit 1; }
sha256sum -c $H/HASHES.txt
for i in 0 1 2 3; do [ -f $O/small.block$i.json ] && [ -f $O/big.block$i.json ] || { echo "Lock 7 is not complete here. Stop."; exit 1; }; done
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
[ "$FREE" -ge 125000 ] || { echo "only $FREE MiB of GPU memory is free: another run is still using the GPU. Stop."; exit 1; }
. .venv/bin/activate
export HF_HOME=$PWD/.hf_cache_l7 PYTHONPATH=src:.:$Q CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 TOKENIZERS_PARALLELISM=false
python $H/run_esc.py $O 2>&1 | tee -a $O/logs/esc.log | grep -vE "it/s|Processed prompts|Rendering prompts" || true
for k in 0 1; do [ -f $O/esc_rep$k.json ] || { echo "NOT complete, see $O/logs/esc.log. Run the same command again."; exit 1; }; done
python $H/analyze_esc.py $O $O/esc_result.json | tee $O/esc_summary.txt
tar czf lock7_esc_results.tgz $O/esc_rep0.json $O/esc_rep1.json $O/esc_result.json $O/esc_summary.txt $O/logs/esc.log && echo "DONE: download lock7_esc_results.tgz"

#!/usr/bin/env bash
# Lock 4 generation: GSM8K-train, 2,000 fixed questions, greedy + 8 samples per model.
# Decoding = Study B (confirm_b/PREREGISTRATION.md). Run from the repository root.
#
#   bash protocols/v3_decision/confirm_c/run_gen_lock4.sh OUTDIR [par|seq]
#
# seq (default): one GPU, the two models one after the other (Phi-4-mini first, then phi-4).
# par (optional, needs 2 GPUs): Phi-4-mini-instruct on GPU 0 and phi-4 on GPU 1, at the same time.
# Same questions, decoding and seeds in both modes (seed = stable_seed(model|dataset|qid) + i, so
# results do not depend on the mode or on what else runs). Only the wall time differs.
# Interrupted? Run the same command again with the same mode: build_pool.py repairs the cut tail
# and resumes. The mode is recorded in OUTDIR/MODE and a different mode is refused, because
# CUDA_VISIBLE_DEVICES is part of the pool manifest and a changed value blocks the resume.
set -euo pipefail
O=${1:?usage: run_gen_lock4.sh OUTDIR [par|seq]}; MODE=${2:-seq}
export VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONPATH=src:. TOKENIZERS_PARALLELISM=false
Q=protocols/v3_decision/confirm_c/qids_lock4_gsm8k_train_2000.txt
[ -f "$Q" ] || { echo "missing $Q (run from the repository root)"; exit 2; }
[ "$(wc -l < "$Q")" = 2000 ] || { echo "$Q must have 2000 lines"; exit 2; }
O=$(realpath -m "$O"); mkdir -p "$O/logs"

NG=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
[ "$MODE" = auto ] && { [ "$NG" -ge 2 ] && MODE=par || MODE=seq; }
[ "$MODE" = par ] && [ "$NG" -lt 2 ] && { echo "par needs 2 GPUs, found $NG"; exit 2; }
if [ -f "$O/MODE" ] && [ "$(cat "$O/MODE")" != "$MODE" ]; then
  echo "$O was started in mode $(cat "$O/MODE"); resume with that mode (or use a new OUTDIR)"; exit 2
fi
echo "$MODE" > "$O/MODE"
echo "mode=$MODE gpus=$NG"; nvidia-smi --query-gpu=index,name,memory.total --format=csv

gen() {  # gen TAG MODEL GPU
  local tag=$1 model=$2 gpu=$3
  # own compile/kernel caches so two engines never write the same cache directory
  export VLLM_CACHE_ROOT="$O/cache_$tag" TRITON_CACHE_DIR="$O/cache_$tag/triton" CUDA_VISIBLE_DEVICES=$gpu
  python build_pool.py --model "$model" --dataset gsm8k --split train --qids-file "$Q" --n-samples 8 \
    --temperature 1.0 --top-p 1.0 --max-tokens 8192 --max-model-len 10240 \
    --out "$O/gsm8k_train_$tag.jsonl.gz"
}

if [ "$MODE" = par ]; then
  ( gen qs microsoft/Phi-4-mini-instruct 0 ) > "$O/logs/qs.log" 2>&1 & P1=$!
  ( gen qb microsoft/phi-4 1 )               > "$O/logs/qb.log" 2>&1 & P2=$!
  R1=0; R2=0
  wait $P1 || R1=$?
  wait $P2 || R2=$?
  echo "exit codes: qs=$R1 qb=$R2"
  if [ $R1 -ne 0 ] || [ $R2 -ne 0 ]; then echo "FAILED, see $O/logs; rerun the same command to resume"; exit 1; fi
else
  gen qs microsoft/Phi-4-mini-instruct 0 2>&1 | tee "$O/logs/qs.log"
  gen qb microsoft/phi-4 0 2>&1 | tee "$O/logs/qb.log"
fi

python - "$O" <<'PY'
import gzip, json, sys
O = sys.argv[1]; want = {l.strip() for l in open("protocols/v3_decision/confirm_c/qids_lock4_gsm8k_train_2000.txt") if l.strip()}
ok = True
for tag in ("qs", "qb"):
    got = set()
    with gzip.open(f"{O}/gsm8k_train_{tag}.jsonl.gz", "rt") as f:
        for line in f:
            got.add(json.loads(line)["query_id"])
    print(tag, "questions:", len(got), "missing:", len(want - got), "extra:", len(got - want))
    ok &= (got == want)
sys.exit(0 if ok else 1)
PY
echo "DONE: both pools complete (2000 questions each)"

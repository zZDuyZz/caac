#!/usr/bin/env bash
# Study B generation: one pair, three benchmarks, greedy + 8 samples per model. Usage: bash run_gen.sh SMALL BIG OUTDIR
# Same decoding for every model (PREREGISTRATION.md). Run inside the repo root on a GPU box with vLLM installed.
set -euo pipefail
QS=$1; QB=$2; O=$3; mkdir -p "$O"
export VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONPATH=src:.
DEC="--temperature 1.0 --top-p 1.0"
for pair in "qs $QS" "qb $QB"; do set -- $pair; tag=$1; model=$2
  python build_pool.py --model "$model" --dataset gsm8k         --n-samples 8 $DEC --max-tokens 8192  --max-model-len 10240 --out "$O/gsm8k_$tag.jsonl.gz"
  python build_pool.py --model "$model" --dataset math500       --n-samples 8 $DEC --max-tokens 16384 --max-model-len 18432 --out "$O/math500_$tag.jsonl.gz"
  python build_pool.py --model "$model" --dataset arc_challenge --n-samples 8 $DEC --max-tokens 2048  --max-model-len 4096  --out "$O/arc_challenge_$tag.jsonl.gz"
done

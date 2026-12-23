#!/usr/bin/env bash
# =============================================================================
# GPU SESSION 2: run everything (called by session2_all.sh; can run alone after setup).
# - Automatic smoke test (smoke_check.py) instead of eyeballing: STOP on failure before spending hours.
# - Each stage writes a marker /workspace/.s2_done_<name>: a rerun SKIPS finished stages
#   (build_pool already resumes per question). Delete the markers to force a rerun: rm /workspace/.s2_done_*
# - At the end: s2_summary.md (the short summary to read), collect outputs/s2, make the tarball.
# =============================================================================
set -uo pipefail
export HF_HOME=/workspace/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:.
# Day 1 ran with the FlashInfer sampler OFF (the 'runtime' image has no nvcc to JIT it) -> keep it
# OFF for every pool so all pools share one configuration. Recorded in each manifest (env_flags).
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
# shellcheck disable=SC1091
set +u; source /workspace/venv/bin/activate; set -u     # built by session2_setup.sh (Python 3.12 + vLLM 0.32.0, V1); +u: the activate script may read unset variables
cd /workspace/caac
# 2026-11-06: new main pair (CAAC_MASTER §13.10). File names: qs = small model, qb = large model.
# 2026-11-20: the pair can be overridden for the second model family (CAAC_MASTER §12.7t), always
# under its OWN TAG, e.g. TAG=v4g QS=google/gemma-4-E2B-it QB=google/gemma-4-12B-it PLAN=pair2.
# The pair is locked per TAG (models.lock), like the caps.
QS=${QS:-Qwen/Qwen3.5-2B}; QB=${QB:-Qwen/Qwen3.5-9B}
# PLAN: "" = the Qwen run (2a test pools, then 2b A3 + hidden); "pair2" = second family, test-set pools only.
PLAN=${PLAN:-}
case "$PLAN" in ""|pair2) ;; *) echo "invalid PLAN: '$PLAN' (leave empty or pair2)"; exit 1;; esac
# Protocol tag + token caps. TAG=v2 = day-1 protocol (cap 1024 MATH / 512 GSM8K, max_model_len 2048),
# kept for the appendix ("tight token budget"). A new TAG gets its own pools_<TAG>/, outputs/s2_<TAG>/
# and marker files, so it never touches day-1 data. Caps for the new protocol come from the cap probe
# (STOP_AFTER=capprobe -> cap_curve.py prints "RECOMMEND: MT_M=.. MT_G=.. MML=.."):
#   TAG=v3 MT_M=<..> MT_G=<..> MML=<..> bash session2_all.sh
TAG=${TAG:-v2}; MT_M=${MT_M:-1024}; MT_G=${MT_G:-512}
case "${STOP_AFTER:-}" in ""|card|capprobe|test_pools|smoke) ;; *) echo "invalid STOP_AFTER: '$STOP_AFTER' (use card, capprobe, smoke or test_pools)"; exit 1;; esac
# Decoding per model (2026-11-16). Empty = the old protocol (temperature 0.7 only, no top-k, no
# penalty), which reproduces v2/v3 exactly. A new TAG sets both to the vendor profile read from
# the model card (STOP_AFTER=card prints it from the local cache), e.g.
#   DEC_QS="--temperature 1.0 --top-p 1.0 --top-k 20 --presence-penalty 2.0"
# The strings go into protocol.lock, every manifest and every record.
DEC_QS=${DEC_QS:-}; DEC_QB=${DEC_QB:-}
if { [ -n "$DEC_QS" ] && [ -z "$DEC_QB" ]; } || { [ -z "$DEC_QS" ] && [ -n "$DEC_QB" ]; }; then
  echo "DEC_QS and DEC_QB must both be set or both empty (two models, one protocol)"; exit 1
fi
dec() { if [ "$1" = "$QS" ]; then echo "$DEC_QS"; else echo "$DEC_QB"; fi; }
# Every set the run generates, with its cap. preflight_prompts.py checks each prompt against
# max_model_len; for a new TAG it also chooses max_model_len, so the value is never guessed.
SETS="--set math500:test::$MT_M --set gsm8k:test::$MT_G \
 --set gsm8k:train:qids/a3_gsm8k_train.txt:$MT_G --set math_train:train:qids/a3_math_train.txt:$MT_M \
 --set math_test_ex500:test:qids/a3_math_test_ex500.txt:$MT_M"
if [ "$TAG" = v2 ]; then MML=${MML:-2048}; fi
P=/workspace/pools_$TAG; H=/workspace/hidden; M=/workspace
if [ "$TAG" = v2 ]; then OUT=outputs/s2; MK=".s2_done_"; BULK=$M/s2_bulk.tar; OUTTAR=$M/s2_outputs.tar.gz
else OUT=outputs/s2_$TAG; MK=".s2_done_${TAG}_"; BULK=$M/s2_bulk_$TAG.tar; OUTTAR=$M/s2_outputs_$TAG.tar.gz; fi
mkdir -p "$P" "$H" "$OUT"
if [ "${STOP_AFTER:-}" = card ]; then   # print the OFFICIAL decoding advice from the cached model card, then stop
  python print_model_card.py $QS $QB | tee "$OUT/model_card_sampling.txt"
  echo; echo ">>> Read the lines above ($OUT/model_card_sampling.txt). No GPU time spent yet."; exit 0
fi
if [ "${STOP_AFTER:-}" != capprobe ] && [ -z "${MML:-}" ]; then
  MML=$(python preflight_prompts.py --model $QS --model $QB $SETS) || { echo "preflight failed"; exit 1; }
fi
MML=${MML:-2048}
# One protocol per TAG: every pool of a tag shares the caps, the context length and the GPU
# type. The lock sits in $OUT, which travels in the outputs tarball, so a second machine is
# checked against the first -- calibration pools at other caps than the test pools would
# break the exchangeability the certificate rests on, and nothing downstream would notice.
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
LOCK="$OUT/protocol.lock"; NOW="MT_M=$MT_M MT_G=$MT_G MML=$MML GPU=$GPU_NAME DEC_QS=[$DEC_QS] DEC_QB=[$DEC_QB] MNS=${MAX_NUM_SEQS:-default}"
if [ "${STOP_AFTER:-}" != capprobe ]; then
  if [ -f "$LOCK" ] && [ "$(cat "$LOCK")" != "$NOW" ]; then
    echo "!!!!!! PROTOCOL DIFFERS from the existing pools of TAG=$TAG:"
    echo "   locked   : $(cat "$LOCK")"
    echo "   this run : $NOW"
    echo "   Rerun with the SAME MT_M/MT_G and the same GPU type as before. To change the cap, use a new TAG."
    [ "${ALLOW_PROTOCOL_CHANGE:-0}" = 1 ] || exit 1
  fi
  [ -f "$LOCK" ] || echo "$NOW" > "$LOCK"
  # The model pair is part of the protocol too (2026-11-20). Kept in its own file so the
  # protocol.lock of existing tags (v4) stays byte-identical; created on the first run that has it.
  MLOCK="$OUT/models.lock"; MNOW="QS=$QS QB=$QB PLAN=${PLAN:-qwen}"
  if [ -f "$MLOCK" ] && [ "$(cat "$MLOCK")" != "$MNOW" ]; then
    echo "!!!!!! MODEL PAIR DIFFERS from TAG=$TAG: locked [$(cat "$MLOCK")], this run [$MNOW]. A new pair needs a new TAG."; exit 1
  fi
  [ -f "$MLOCK" ] || echo "$MNOW" > "$MLOCK"
fi
if [ "${STOP_AFTER:-}" = capprobe ]; then echo "PROTOCOL: TAG=$TAG cap probe (train sets, cap ${PROBE_CAP:-4096}, max_model_len ${PROBE_MML:-6144}, ${PROBE_NS:-2} samples)  FLASHINFER_SAMPLER=$VLLM_USE_FLASHINFER_SAMPLER"
else echo "PROTOCOL: TAG=$TAG  max_tokens MATH=$MT_M GSM8K=$MT_G  max_model_len=$MML  FLASHINFER_SAMPLER=$VLLM_USE_FLASHINFER_SAMPLER"; fi
echo "DECODING: small [${DEC_QS:-temperature 0.7 only}]  big [${DEC_QB:-temperature 0.7 only}]"
T0=$(date +%s)
FREE_GB=$(df -BG --output=avail "$M" 2>/dev/null | tail -1 | tr -dc '0-9')
echo "Free space at $M: ${FREE_GB:-?} GB$([ "${FREE_GB:-99}" -lt 10 ] && echo '   !!!!!! BELOW 10 GB: pool + tarball may not fit')"
# MAX_NUM_SEQS (optional, 2026-11-20): vLLM's number of concurrent sequences; unset = vLLM default (256).
# A pool-level protocol setting like the caps: it goes into protocol.lock, so every later session of this TAG
# must use the same value, and into every manifest. Set it only for a NEW TAG/pool, never to resume an old one.
BP="python build_pool.py --max-model-len $MML${MAX_NUM_SEQS:+ --max-num-seqs $MAX_NUM_SEQS}"   # DEFAULT configuration (batch 150, vLLM default max_num_seqs), thinking OFF

# Elapsed time only. The old VND figure used a default rate ~3.7x below the real price (Day 2a:
# script ~52.6k VND/h vs 194,830 VND/h on the rental page), so no cost is printed unless the
# real hourly rate is given: RATE_VND_H=194830. Counts from this script's start, not from rental.
tick() { local e=$(( $(date +%s) - T0 )); printf '[%02dh%02dm' $((e/3600)) $(((e%3600)/60))
  [ -n "${RATE_VND_H:-}" ] && printf ' | ~%d VND since the script started' $((e*RATE_VND_H/3600)); printf '] '; }
# runpool <label> <build_pool args...>: one pool, timed, checked right after it is written
# (truncation, thinking leaks, tokens/s -> $OUT/pool_times.tsv). The check never stops the run.
runpool() {
  local label=$1; shift; local t1 out="" a prev=""
  for a in "$@"; do [ "$prev" = "--out" ] && out=$a; prev=$a; done
  t1=$(date +%s)
  $BP "$@" || return 1
  python pool_check.py "$out" --label "$label" --seconds $(( $(date +%s) - t1 )) --times "$OUT/pool_times.tsv"
  return 0
}
stage() {  # stage <name> <function>
  if [ -f "$M/$MK$1" ]; then echo "$(tick)#### $1: already done, skipped"; return 0; fi
  echo "$(tick)#### $1: START"
  if "$2"; then touch "$M/$MK$1"; echo "$(tick)#### $1: XONG"; else echo "$(tick)#### $1: LỖI"; return 1; fi
}
die() { echo; echo "!!!!!! STOP: $* !!!!!!  (the machine is STILL BILLING: save the log, and shut the machine down if it cannot be fixed)"; exit 1; }

# ---------------------------------------------------------------- stages
s0_capprobe() {
  # The cap is a protocol hyperparameter, so it is chosen on TRAIN questions (no test item is
  # touched) drawn stratified with seed 1 -- the loaders' first N follow file order, which is
  # not random. Greedy + 2 samples at a cap far above need; cap_curve.py reads lengths only.
  PR=$M/probe_$TAG; mkdir -p "$PR"
  [ -f qids/probe_math_train.txt ]  || python make_qids.py --dataset math_train --n 200 --seed 1 --out qids/probe_math_train.txt || return 1
  [ -f qids/probe_gsm8k_train.txt ] || python make_qids.py --dataset gsm8k --split train --n 200 --seed 1 --out qids/probe_gsm8k_train.txt || return 1
  # PROBE_CAP / PROBE_MML default to the first probe (4096 / 6144). The 2026-11-16 probe showed MATH
  # still 30% cut at 4096, so a second probe runs the SAME questions at a higher cap under its own
  # TAG (e.g. TAG=v3long PROBE_CAP=12288 PROBE_MML=14336), leaving the first probe untouched.
  PROBE_CAP=${PROBE_CAP:-4096}; PROBE_MML=${PROBE_MML:-6144}
  PSETS="--set math_train:train:qids/probe_math_train.txt:$PROBE_CAP --set gsm8k:train:qids/probe_gsm8k_train.txt:$PROBE_CAP"
  python preflight_prompts.py --model $QS --model $QB $PSETS --max-model-len $PROBE_MML || return 1
  PB="python build_pool.py --max-model-len $PROBE_MML --max-tokens $PROBE_CAP --n-samples ${PROBE_NS:-2}"
  for MD in "$QS qs" "$QB qb"; do
    set -- $MD
    $PB $(dec $1) --model $1 --dataset math_train --split train --qids-file qids/probe_math_train.txt --out "$PR/math_train_$2.jsonl.gz" || return 1
    $PB $(dec $1) --model $1 --dataset gsm8k --split train --qids-file qids/probe_gsm8k_train.txt --out "$PR/gsm8k_train_$2.jsonl.gz" || return 1
  done
  python cap_curve.py "$PR"/math_train_qs.jsonl.gz "$PR"/math_train_qb.jsonl.gz "$PR"/gsm8k_train_qs.jsonl.gz "$PR"/gsm8k_train_qb.jsonl.gz \
    | tee "$OUT/cap_curve.txt"
  cp qids/probe_* "$OUT"/
  tar -czf "$M/probe_$TAG.tar.gz" -C "$M" "probe_$TAG" "caac/$OUT" 2>/dev/null || true
  return 0
}
s0_smoke() {
  rm -f "$P"/smoke_*
  $BP $(dec $QS) --model $QS --dataset gsm8k   --n-questions 5 --n-samples 4 --max-tokens 2048 --out "$P/smoke_gsm8k.jsonl.gz" || return 1
  $BP $(dec $QS) --model $QS --dataset math500 --n-questions 5 --n-samples 4 --max-tokens 4096 --out "$P/smoke_math.jsonl.gz" || return 1
  # the large model must also load and generate BEFORE ~1 hour is spent on the small-model pool
  $BP $(dec $QB) --model $QB --dataset gsm8k   --n-questions 3 --n-samples 2 --max-tokens 2048 --out "$P/smoke_gsm8k_qb.jsonl.gz" || return 1
  python smoke_check.py "$P/smoke_gsm8k.jsonl.gz"    --min-correct 3 || return 1
  python smoke_check.py "$P/smoke_math.jsonl.gz"     --min-correct 1 || return 1
  python smoke_check.py "$P/smoke_gsm8k_qb.jsonl.gz" --min-correct 2 || return 1
  # A4 reads hidden states through transformers, a different code path from vLLM. Try it on
  # 5 questions now so that a failure is known hours before s5_hidden. Never fatal.
  if [ "$PLAN" = pair2 ]; then echo "HIDDEN SMOKE: skipped (pair2 extracts no hidden state)"
  elif timeout 900 python extract_hidden.py --model $QS --dataset gsm8k --n-questions 5 \
       --out "$H/smoke_hidden.npz" > "$M/smoke_hidden_$TAG.log" 2>&1; then
    echo "HIDDEN SMOKE OK"
  else
    echo "!!!!!! HIDDEN SMOKE FAIL: the pools are NOT affected and continue. See $M/smoke_hidden_$TAG.log:"
    tail -8 "$M/smoke_hidden_$TAG.log"
  fi
  rm -f "$H"/smoke_hidden.npz*
  rm -f "$P"/smoke_*
}
s0_params() {
  # Exact parameter counts from the safetensors headers (vision/audio towers excluded). The FLOPs
  # axis uses the registry, so the registry is updated from this file before any analysis.
  python verify_params.py --weights $QS --weights $QB | tee "$OUT/params_verified.txt"
  return 0
}
# TEST pools hold the same draws as the A3 calibration pools: 16 small / 8 big (2026-11-20).
# certify.py/resplit.py use the smallest number of draws present in EVERY split, CAAC samples at
# most 16 and PriceCheck races at most 6 big votes, so draws above 16/8 never reached a result and
# made the test pools differ in structure from calibration (MASTER, design weakness 6).
s1_test_pools() {
  runpool math500_qs $(dec $QS) --model $QS --dataset math500 --n-samples 16 --max-tokens $MT_M --out "$P/math500_qs.jsonl.gz" || return 1
  runpool math500_qb $(dec $QB) --model $QB --dataset math500 --n-samples 8 --max-tokens $MT_M --out "$P/math500_qb.jsonl.gz" || return 1
  runpool gsm8k_qs   $(dec $QS) --model $QS --dataset gsm8k   --n-samples 16 --max-tokens $MT_G  --out "$P/gsm8k_qs.jsonl.gz"   || return 1
  runpool gsm8k_qb   $(dec $QB) --model $QB --dataset gsm8k   --n-samples 8 --max-tokens $MT_G  --out "$P/gsm8k_qb.jsonl.gz"   || return 1
}
s2_compare() {
  # Pool A2 is Qwen2.5 -> no reproduction check against A2 any more. Replaced by a DETERMINISM CHECK:
  # regenerate the first 30 GSM8K questions (same model, same seed, other batch) and compare with the main pool.
  # V1 is not batch-invariant, so small differences are possible: REPORT ONLY, do not block.
  rm -f "$P"/det_gsm8k_qs*
  # (a) SAME batch composition as the main pool's first batch (150 questions, 16 samples,
  #     batch-size 150). Nothing about the generate() call differs, so this is the run-to-run
  #     variation of identical requests (engine scheduling or this pipeline). Expect ~100%.
  $BP $(dec $QS) --model $QS --dataset gsm8k --n-questions 150 --n-samples 16 --batch-size 150 \
      --max-tokens $MT_G --out "$P/det_same_gsm8k_qs.jsonl.gz" || return 0
  python compare_pools.py "$P/gsm8k_qs.jsonl.gz" "$P/det_same_gsm8k_qs.jsonl.gz" \
      | tee "$OUT/determinism_same_batch.txt"
  # (b) DIFFERENT batch composition (30 questions, 4 samples). vLLM V1 is not batch-invariant,
  #     so this is expected to disagree; reporting both arms separates the two causes in the
  #     Limitations section instead of leaving one alarming number.
  $BP $(dec $QS) --model $QS --dataset gsm8k --n-questions 30 --n-samples 4 --max-tokens $MT_G --out "$P/det_gsm8k_qs.jsonl.gz" || return 0
  python compare_pools.py "$P/gsm8k_qs.jsonl.gz" "$P/det_gsm8k_qs.jsonl.gz" | tee "$OUT/determinism_gsm8k_qs.txt"
  return 0
}
s3_cross() {
  # Arm (a) of s2_compare again -- same slice, seeds and batch composition -- on THIS machine,
  # when the test pools were generated on another one (session2_restore.sh leaves the flag).
  # It measures whether two machines of the same GPU type produce the same pool. Report only.
  [ "${SKIP_CROSS:-0}" = 1 ] && { echo "cross-machine check: skipped (SKIP_CROSS=1)"; return 0; }   # ~7.4 min of GPU (Day 2a det_same: 443 s)
  [ -f "$M/.s2_restored_$TAG" ] && [ -f "$P/gsm8k_qs.jsonl.gz" ] || { echo "test pool generated on this machine: no cross-machine check needed"; return 0; }
  rm -f "$P"/det_cross_gsm8k_qs*
  $BP $(dec $QS) --model $QS --dataset gsm8k --n-questions 150 --n-samples 16 --batch-size 150 \
      --max-tokens $MT_G --out "$P/det_cross_gsm8k_qs.jsonl.gz" || return 0
  python compare_pools.py "$P/gsm8k_qs.jsonl.gz" "$P/det_cross_gsm8k_qs.jsonl.gz" \
      | tee "$OUT/determinism_cross_machine.txt"
  return 0
}
# A3 = train + calibration. Calibration must run the SAME policies as test, so it needs as many
# draws as any policy may take: CAAC samples up to 16 from the small model, and PriceCheck's
# races draw up to 6 re-solves from the big one (8 leaves headroom).
# 2026-11-20 (Day 2b budget, CAAC_MASTER §12.7q/§12.7s): the big model draws NB_A3 samples (6 =
# PriceCheck's maximum; certify/resplit use the smallest count present in every split), and the
# train sets can be nested random subsets (subset_qids.py) that grow later without regenerating.
# Order = priority: calibration first, so a run cut short still has what the certificate needs.
NB_A3=${NB_A3:-8}
# Small-model draws of the A3 pools (train + calibration). Default 16 = the 2a test pools. 8 is the Day 2b
# plan (CAAC_MASTER §12.7y): certify.py/resplit.py use the smallest draw count present in EVERY split,
# so CAAC then samples at most 8 small draws (run certify with --k-steps 2,4,8). It changes the method's
# maximum k, so it must be declared before the freeze and justified on train/calib, never on test.
NS_A3=${NS_A3:-16}
Q_MATH_CAL=${Q_MATH_CAL:-qids/a3_math_test_ex500.txt}
Q_MATH_TRAIN=${Q_MATH_TRAIN:-qids/a3_math_train.txt}
Q_GSM_TRAIN=${Q_GSM_TRAIN:-qids/a3_gsm8k_train.txt}
# ORDER (decided 21/11, for the case a rental is cut short): MATH calib -> GSM8K train -> MATH train.
# MATH calib is the anchor; GSM8K is the second benchmark; MATH train is the most dispensable (certify can split
# the calib pool when no train pool exists). Each pool resumes by batches, so a rerun continues where it stopped.
s4_a3() {
  local f
  for f in "$Q_MATH_CAL" "$Q_MATH_TRAIN" "$Q_GSM_TRAIN"; do [ -s "$f" ] || { echo "missing qids $f"; return 1; }; done
  runpool a3_math_test_ex500_qs $(dec $QS) --model $QS --dataset math_test_ex500 --split test --qids-file "$Q_MATH_CAL" --n-samples $NS_A3 --max-tokens $MT_M --out "$P/a3_math_test_ex500_qs.jsonl.gz" || return 1
  runpool a3_math_test_ex500_qb $(dec $QB) --model $QB --dataset math_test_ex500 --split test --qids-file "$Q_MATH_CAL" --n-samples $NB_A3 --max-tokens $MT_M --out "$P/a3_math_test_ex500_qb.jsonl.gz" || return 1
  runpool a3_gsm8k_train_qs $(dec $QS) --model $QS --dataset gsm8k --split train --qids-file "$Q_GSM_TRAIN" --n-samples $NS_A3 --max-tokens $MT_G --out "$P/a3_gsm8k_train_qs.jsonl.gz" || return 1
  runpool a3_gsm8k_train_qb $(dec $QB) --model $QB --dataset gsm8k --split train --qids-file "$Q_GSM_TRAIN" --n-samples $NB_A3 --max-tokens $MT_G --out "$P/a3_gsm8k_train_qb.jsonl.gz" || return 1
  runpool a3_math_train_qs $(dec $QS) --model $QS --dataset math_train --split train --qids-file "$Q_MATH_TRAIN" --n-samples $NS_A3 --max-tokens $MT_M --out "$P/a3_math_train_qs.jsonl.gz" || return 1
  runpool a3_math_train_qb $(dec $QB) --model $QB --dataset math_train --split train --qids-file "$Q_MATH_TRAIN" --n-samples $NB_A3 --max-tokens $MT_M --out "$P/a3_math_train_qb.jsonl.gz" || return 1
}
# Second model family (PLAN=pair2): the MATH-500 test set only, NS_P2 small / NB_P2 big draws, same
# caps and context length as the Qwen tag (pass MT_M/MT_G/MML explicitly). Calibration and test
# for this pair come from resplitting these 500 questions (resplit.py), declared before reading them.
NS_P2=${NS_P2:-8}; NB_P2=${NB_P2:-4}
# Q_P2 = optional qids file (e.g. qids/p2_math500_300.txt, a nested random subset of MATH-500) to cut the pool.
s7_pair2() {
  local qf=""; [ -n "${Q_P2:-}" ] && qf="--qids-file $Q_P2"
  runpool p2_math500_qs $(dec $QS) --model $QS --dataset math500 $qf --n-samples $NS_P2 --max-tokens $MT_M --out "$P/math500_qs.jsonl.gz" || return 1
  runpool p2_math500_qb $(dec $QB) --model $QB --dataset math500 $qf --n-samples $NB_P2 --max-tokens $MT_M --out "$P/math500_qb.jsonl.gz" || return 1
}
s5_hidden() {
  python extract_hidden.py --model $QS --dataset math500 --out "$H/math500_qs.npz" || return 1
  python extract_hidden.py --model $QS --dataset gsm8k   --out "$H/gsm8k_qs.npz" || return 1
  python extract_hidden.py --model $QS --dataset gsm8k --split train --qids-file "$Q_GSM_TRAIN" --out "$H/a3_gsm8k_train_qs.npz" || return 1
  python extract_hidden.py --model $QS --dataset math_train --split train --qids-file "$Q_MATH_TRAIN" --out "$H/a3_math_train_qs.npz" || return 1
  python extract_hidden.py --model $QS --dataset math_test_ex500 --split test --qids-file "$Q_MATH_CAL" --out "$H/a3_math_test_ex500_qs.npz" || return 1
}
s6_collect() {
  cp "$P"/*.jsonl.gz.manifest.json "$OUT"/ 2>/dev/null
  for f in "$P"/*.jsonl.gz; do case "$f" in *.text.*|*.tok.*) ;; *) cp "$f" "$OUT"/;; esac; done
  cp qids/*.txt qids/*.summary.json "$OUT"/ 2>/dev/null
  # one record per machine: a tag's pools may come from two rentals (2a, 2b)
  HN=$(hostname)
  cp "$M/env_s2.txt" "$OUT/env_s2.txt" 2>/dev/null; cp "$M/env_s2.txt" "$OUT/env_s2.$HN.txt" 2>/dev/null
  cp "$M/env_s2_full.txt" "$OUT/env_s2_full.$HN.txt" 2>/dev/null
  cp "$M/smoke_hidden_$TAG.log" "$OUT/smoke_hidden.$HN.log" 2>/dev/null
  ls -1 "$M"/"$MK"* 2>/dev/null | xargs -r -n1 basename > "$OUT/markers.txt"   # for session2_restore.sh
  { echo "--- $(date -u +%FT%TZ) host=$HN stop_after=${STOP_AFTER:-none}"
    echo "tag=$TAG max_tokens_math=$MT_M max_tokens_gsm8k=$MT_G max_model_len=$MML"
    echo "VLLM_USE_FLASHINFER_SAMPLER=$VLLM_USE_FLASHINFER_SAMPLER"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; } >> "$OUT/protocol.txt"
  cp "$H"/*.manifest.json "$OUT"/ 2>/dev/null
  for f in "$P"/*.jsonl.gz; do   # grader disagreement table (written to the log, no file kept)
    case "$f" in *.text.*|*.tok.*|*.regraded.*|*/det_*) continue;; esac
    python regrade_pool.py "$f" --show 15 --out /tmp/rg.jsonl.gz
  done > "$OUT/grader_disagreement.log" 2>&1
  rm -f /tmp/rg.jsonl.gz
  python s2_summary.py --pools "$P" --out "$OUT/s2_summary.md" > /dev/null
  echo "Hidden-state files: $(ls "$H"/*.npz 2>/dev/null | wc -l) (5 after a full run; 0 after part 2a)" >> "$OUT/s2_summary.md"
  if [ "$PLAN" = pair2 ]; then tar -cf "$BULK" -C "$M" "pools_$TAG"   # pair2 has no hidden states (the dir holds the Qwen tag's)
  else tar -cf "$BULK" -C "$M" "pools_$TAG" hidden; fi                # sidecar + hidden: NOT in git
}

# ---------------------------------------------------------------- run
if [ "${STOP_AFTER:-}" = "capprobe" ]; then   # only measure truncation, then stop (no pool is run)
  stage capprobe s0_capprobe || die "cap probe failed"
  echo; echo "$(tick)>>> CAP PROBE DONE. See the 'cap_curve' part above (or $OUT/cap_curve.txt)."
  exit 0
fi
python preflight_prompts.py --model $QS --model $QB $SETS --max-model-len $MML || die "prompt does not fit max_model_len=$MML"
stage s0_smoke s0_smoke      || die "smoke test failed (see 'SMOKE FAIL' above). Little GPU time spent."
stage s0_params s0_params
if [ "${STOP_AFTER:-}" = smoke ]; then   # 2026-11-20: check a new pair loads and generates, then stop
  rm -f "$M/${MK}s0_smoke"               # smoke is rerun anyway on every machine; keep params
  echo "$(tick)>>> SMOKE DONE for QS=$QS QB=$QB (stopped by STOP_AFTER=smoke). See the lines 'BOS at prompt start', 'wrote', 'SMOKE' above."
  exit 0
fi
if [ "$PLAN" = pair2 ]; then
  stage s7_pair2 s7_pair2    || die "pool pair2 failed"
  stage s6_collect s6_collect || die "collecting results failed"
else
stage s1_test_pools s1_test_pools || die "test pool generation failed"
stage s2_compare s2_compare
# STOP_AFTER=test_pools -> stop after the test pools + determinism check and collect for download (2a);
# the next machine restores them with session2_restore.sh and re-runs this command without STOP_AFTER (2b).
if [ "${STOP_AFTER:-}" = "test_pools" ]; then
  stage s6_part1 s6_collect  || die "collecting results failed"
  echo "$(tick)>>> PART 2a DONE (stopped after the test pools by STOP_AFTER). A3/A4 not run yet."
else
  stage s3_cross s3_cross
  stage s4_a3 s4_a3            || die "A3 failed"
  # Hidden states feed one optional ablation; the pools are the deliverable. A failure here
  # must not stop the run before the pools are collected and packed.
  HID_BEFORE=0; [ -f "$M/${MK}s5_hidden" ] && HID_BEFORE=1
  stage s5_hidden s5_hidden    || echo "$(tick)!!!!!! A4 hidden state FAILED: SKIPPED, the pools are not affected. See the log above. Collecting results."
  # hidden states that arrive on a later attempt must still reach the tarball
  [ "$HID_BEFORE" = 0 ] && [ -f "$M/${MK}s5_hidden" ] && rm -f "$M/${MK}s6_collect"
  stage s6_collect s6_collect  || die "collecting results failed"
fi
fi
cp "$M"/s2*.log "$OUT"/ 2>/dev/null || true

# Outputs always leave the machine as a tarball. No push from here: GH_TOKEN never goes on a rental.
tar -czf "$OUTTAR" -C . "$OUT" qids

echo; cat "$OUT/s2_summary.md"
echo
echo "============================================================================"
echo " $(tick)SESSION 2 COMPLETE.  Download to your machine (from PowerShell on your machine):"
echo "   scp -P <PORT> root@<IP>:$BULK .          # sidecar + hidden (required)"
echo "   scp -P <PORT> root@<IP>:$OUTTAR .    # pool + summary"
[ -f "$M/probe_$TAG.tar.gz" ] && echo "   scp -P <PORT> root@<IP>:$M/probe_$TAG.tar.gz .   # cap probe"
echo " Summary: $OUT/s2_summary.md  (in the tarball) or the lines above."
if [ "${STOP_AFTER:-}" = "test_pools" ]; then
  echo " >>> DOWNLOAD THE 2 FILES ABOVE, then delete the machine. The rest (A3 + hidden) runs on a new machine: scp the 2 files to /workspace, bash session2_restore.sh $TAG, rerun THIS command without STOP_AFTER. <<<"
else
  echo " >>> SAU KHI TẢI XONG: DỪNG VÀ XÓA MÁY. <<<"
fi
echo "============================================================================"

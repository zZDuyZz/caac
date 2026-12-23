#!/usr/bin/env bash
# =============================================================================
# GPU SESSION 2, PART 1/2: environment + model/dataset download + A3 qids. Run ONCE.
#   tmux new -s caac
#   bash session2_setup.sh 2>&1 | tee /workspace/s2_setup.log
# The steps after step 0 need no GPU -> finish them, then run session2_run.sh.
# =============================================================================
set -euo pipefail
export HF_HOME=/workspace/hf_cache REPO=/workspace/caac VENV=/workspace/venv
REPO_URL=https://github.com/zZDuyZz/caac.git
# 2026-11-06: model + engine refresh (CAAC_MASTER §5, §13.10). A change HERE must also go into session2_run.sh.
VLLM_VERSION=0.32.0
QS=${QS:-Qwen/Qwen3.5-2B}; QB=${QB:-Qwen/Qwen3.5-9B}
# 2026-11-20: models of the second family are downloaded and template-checked too, e.g.
#   EXTRA_MODELS="google/gemma-4-E2B-it google/gemma-4-12B-it" bash session2_setup.sh
EXTRA_MODELS=${EXTRA_MODELS:-}
mkdir -p "$HF_HOME"

echo "=== 0. GPU (every pool of this run must use the same card type) ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

echo "=== 1. Repo ==="
[ -d "$REPO/.git" ] || git clone "$REPO_URL" "$REPO"
cd "$REPO" && git pull --ff-only && git log --oneline -1

echo "=== 2. Environment: venv Python 3.12 + vLLM $VLLM_VERSION (engine V1) ==="
# vLLM >= 0.32 needs Python >= 3.11; Ubuntu 22.04 ships 3.10 -> build a separate venv with uv.
# Image "runtime" (2026-11-09): no gcc (Triton compiles small C stubs), no python3/pip, no tmux.
if ! command -v gcc >/dev/null 2>&1 || ! command -v python3 >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive TZ=Etc/UTC
  apt-get update -qq && apt-get install -y -qq tmux git curl python3 python3-pip build-essential
fi
command -v uv >/dev/null 2>&1 || python3 -m pip install -q --break-system-packages uv
[ -x "$VENV/bin/python" ] || uv venv -p 3.12 "$VENV"
# shellcheck disable=SC1091
set +u; source "$VENV/bin/activate"; set -u   # +u: the activate script may read unset variables
# --torch-backend=auto: uv picks the torch wheel matching the CUDA driver; old uv lacks this flag -> retry without it
uv pip install "vllm==$VLLM_VERSION" --torch-backend=auto || uv pip install "vllm==$VLLM_VERSION"
uv pip install datasets math-verify==0.9.0 pytest "huggingface_hub"
uv pip install -e .
echo "=== 2b. Same environment as the pools already generated (env_reference.txt) ==="
# vLLM pins torch but lets transformers and others float, so two rental days can differ
# without any error. Compare with the first GPU day and re-pin what moved.
if ! python check_env.py env_reference.txt; then
  PINS=$(python check_env.py env_reference.txt --pins)
  if [ -n "$PINS" ]; then echo "pinning: $PINS"; uv pip install $PINS; fi
  python check_env.py env_reference.txt || {
    echo "!!!!!! Environment DIFFERS from the pools already generated (see above). Check before going on."
    [ "${ALLOW_ENV_DRIFT:-0}" = 1 ] || exit 1; }
fi
python - <<PY
import sys, vllm, transformers, torch
print("python", sys.version.split()[0], "vllm", vllm.__version__, "tf", transformers.__version__,
      "torch", torch.__version__, "cuda", torch.version.cuda)
assert vllm.__version__.startswith("$VLLM_VERSION"), "wrong vLLM version"
assert torch.cuda.is_available(), "torch sees no GPU (driver/CUDA wheel mismatch)"
PY

echo "=== 3. CPU tests (must all pass) ==="
python -m pytest -q -p no:warnings

echo "=== 4. Download models to the cache (wrong repo name -> stop here, no generation time spent) ==="
python - <<PY
from huggingface_hub import snapshot_download
for m in "$QS $QB $EXTRA_MODELS".split():
    p = snapshot_download(m)
    print("  ok", m, "->", p)
PY

echo "=== 4b. Chat template: thinking explicitly OFF (no open <think> in the prompt) ==="
PYTHONPATH=src python - <<PY
from transformers import AutoTokenizer
from caac.data.prompts import build_chat_prompt, strip_template_bos, leading_bos_count
for m in "$QS $QB $EXTRA_MODELS".split():
    tok = AutoTokenizer.from_pretrained(m)
    off = build_chat_prompt(tok, "1+1?", thinking=False)
    on = build_chat_prompt(tok, "1+1?", thinking=True)
    tail = off[-80:].replace(chr(10), "\\n")
    print(f"  {m}: prompt tail (thinking off) = ...{tail}")
    # an open <think> without a close at the end of the prompt means long thinking -> wrong protocol
    assert not off.rstrip().endswith("<think>"), "thinking still on in the prompt"
    assert "<|think|>" not in off, "Gemma: <|think|> in the prompt -> thinking still on"
    print(f"  {m}: thinking on/off differ: {on != off}")
    nb = leading_bos_count(tok, strip_template_bos(tok, off))   # what build_pool sends to vLLM
    print(f"  {m}: BOS at prompt start = {'none (tokenizer has no BOS)' if nb is None else nb}")
    assert nb is None or nb <= 1, f"{m}: {nb} BOS at prompt start (must be exactly 1)"
    if nb == 0: print(f"  !!!!!! {m}: tokenizer has a BOS but the prompt does not -- check before running")
PY

echo "=== 5. A3 qids (stratified random choice, seed 0; deterministic) ==="
mkdir -p qids
[ -f qids/a3_math_train.txt ]      || python make_qids.py --dataset math_train      --n 1000 --out qids/a3_math_train.txt
[ -f qids/a3_math_test_ex500.txt ] || python make_qids.py --dataset math_test_ex500 --split test --n 1000 --out qids/a3_math_test_ex500.txt
[ -f qids/a3_gsm8k_train.txt ]     || python make_qids.py --dataset gsm8k --split train --n 1500 --out qids/a3_gsm8k_train.txt
wc -l qids/*.txt
PYTHONPATH=src python - <<'PY'
# check the counts AND that every A3 qid is in the dataset; otherwise stop (set -e) before spending GPU hours
from caac.data.benchmarks import load_benchmark as L
EXPECT = {("math500","test"): 500, ("gsm8k","test"): 1319, ("gsm8k","train"): 7473,
          ("math_train","train"): 7499, ("math_test_ex500","test"): 4501}
ids = {}
for (name, split), n in EXPECT.items():
    items = L(name, split=split); ids[(name, split)] = {it["id"] for it in items}
    print(f"  {name:16} {split:5} {len(items)} (need {n})")
    assert len(items) == n, f"{name}/{split}: {len(items)} != {n}"
for (name, split), f, n in [(("gsm8k","train"),"qids/a3_gsm8k_train.txt",1500),
                            (("math_train","train"),"qids/a3_math_train.txt",1000),
                            (("math_test_ex500","test"),"qids/a3_math_test_ex500.txt",1000)]:
    q = [l.strip() for l in open(f) if l.strip()]
    assert len(q) == n and len(set(q)) == n, f"{f}: {len(q)} lines"
    miss = [x for x in q if x not in ids[(name, split)]]
    assert not miss, f"{f}: {len(miss)} qids not in the dataset (e.g. {miss[:3]})"
    print(f"  {f}: {n} valid qids")
PY
{ python --version; uv pip freeze | grep -iE "^(vllm|torch|transformers|datasets|math-verify|huggingface|flashinfer|triton)"; } > /workspace/env_s2.txt
nvidia-smi --query-gpu=name,driver_version --format=csv >> /workspace/env_s2.txt
uv pip freeze > /workspace/env_s2_full.txt     # the whole environment, for the record
echo "=== SETUP XONG -> bash session2_run.sh ==="

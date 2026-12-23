"""Usage: python prepare7.py QIDS OUT_DIR [DATASET_REVISION]
Writes prompts.jsonl (no reference answer) and, in a separate file that the generator never opens, gold.json."""
import json, sys
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import HfApi
import common7 as c

ids, out = c.read_ids(sys.argv[1]), Path(sys.argv[2])
rev = sys.argv[3] if len(sys.argv) > 3 else HfApi().dataset_info(c.DATASET).sha
D = {r["question_id"]: r for r in load_dataset(c.DATASET, split="test", revision=rev)}
missing = [i for i, _ in ids if i not in D]
changed = [i for i, h in ids if i in D and c.text_hash(D[i]["question"]) != h]
print(f"revision {rev}: {len(ids)} ids, {len(missing)} missing, {len(changed)} with an edited opening")
if len(missing) + len(changed) > 0.02 * len(ids):
    sys.exit("the ids do not match this dataset. Stop.")
use = [i for i, _ in ids if i in D]
with open(out / "prompts.jsonl", "w", encoding="utf-8") as f:
    for i in use:
        f.write(json.dumps({"id": i, "prompt": c.prompt(D[i]["question"], D[i]["options"])}, ensure_ascii=False) + "\n")
json.dump({str(i): [D[i]["answer"], D[i]["category"]] for i in use}, open(out / "gold.json", "w"))
json.dump({"dataset": c.DATASET, "revision": rev, "missing": missing, "edited_opening": changed}, open(out / "data.json", "w"), indent=1)

"""Verdicts of the label-sensitivity runs. Usage: python label_sensitivity.py OUT.json DIR_NAME=PATH ...  (each PATH holds map.jsonl)"""
import json, sys
out = {}
for a in sys.argv[2:]:
    k, p = a.split("=")
    out[k] = [{"pool": r["pool"], "measure": r["measure"], "verdict": r["verdict"], "naive_go": bool(r["naive_go"])} for r in map(json.loads, open(p + "/map.jsonl"))]
json.dump(out, open(sys.argv[1], "w"), indent=0)

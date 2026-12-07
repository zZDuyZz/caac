"""Sample floors of the relative quality test with no disagreement between the models (R4 'minimum_questions_zero_errors').
Calls the audit's own function; changes nothing. Usage: python floors.py REPO_ROOT OUT.json"""
import sys, json
sys.path.insert(0, sys.argv[1] + "/src")
from caac.pool_v1.report import rel_quality_floor
out = {mode: {str(m): rel_quality_floor(0.02, 0.10 / m, mode) for m in (1, 30)} for mode in ("fixed_n", "anytime")}
json.dump(out, open(sys.argv[2], "w"), indent=1); print(out)

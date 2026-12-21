import json, os
H = os.path.dirname(os.path.abspath(__file__))
a = json.load(open(os.path.join(H, "..", "confirm_b", "audit_lock_v3_studyB.json")))
b = json.load(open(os.path.join(H, "audit_lock_v3_lock4.json")))
d = sorted(k for k in a if a[k] != b[k]); assert d == ["audit", "note", "test_split"], d
x = dict(a["audit"]); y = dict(b["audit"]); assert x.pop("eps") == 0.02 and y.pop("eps") == 0.05 and x == y
print("ok: only audit.eps, note and test_split differ from the Study B lock")

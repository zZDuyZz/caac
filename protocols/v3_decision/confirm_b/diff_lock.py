import json
a=json.load(open("../../audit_lock_v3.json")); b=json.load(open("audit_lock_v3_studyB.json"))
assert sorted(k for k in a if a[k]!=b[k])==["cost","note","pairs"]; ca,cb=dict(a["cost"]),dict(b["cost"]); ca["measures"]=dict(ca["measures"]); cb["measures"]={k:v for k,v in cb["measures"].items() if k in ca["measures"]}; assert ca==cb, "unexpected difference"
pa,pb=dict(a["pairs"]),dict(b["pairs"]); pa.pop("nominal_params_b"); pb.pop("nominal_params_b"); pa["primary"]=dict(pa["primary"]); pb["primary"]={k:v for k,v in pb["primary"].items() if k in pa["primary"]}; assert pa==pb
print("ok: only pairs (params, primary), cost.measures and note differ")

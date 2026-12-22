"""Answer extraction for RouterBench GSM8K responses. Reads responses only, never the gold answer or the source's score."""
import re,ast
NUM=re.compile(r'(?<![\w.])-?\$?\d[\d,]*(?:\.\d+)?')
def text(x):
    s=str(x)
    try:
        v=ast.literal_eval(s) if s.startswith('[') else s
        return ' '.join(map(str,v)) if isinstance(v,(list,tuple)) else str(v)
    except Exception:return s
def answer(x):
    """last number of the response, after cutting a run-on 'Question:' continuation; None if there is no number"""
    s=re.split(r'\n\s*Question\s*:',text(x))[0]
    m=NUM.findall(s)
    if not m:return None
    t=m[-1].replace('$','').replace(',','').rstrip('.')
    try:v=float(t)
    except ValueError:return None
    return str(int(v)) if v==int(v) and abs(v)<1e15 else repr(round(v,6))

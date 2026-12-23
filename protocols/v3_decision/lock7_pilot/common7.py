"""Shared by the Lock 7 pilot scripts: questions, prompt and grade. No GPU library is imported here."""
import hashlib, json, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASET = "TIGER-Lab/MMLU-Pro"
LETTERS = "ABCDEFGHIJ"
CAP = 4096                       # max new tokens, every model and every draw
# tag: (model, parameters used per generated token in billions, draws)
# Source of the parameter counts: the model cards (Gemma 4: 3.8B active, 4.5B effective, 30.7B; Qwen3.6: 3B activated, 27B).
MODELS = {
    "g_moe": ("google/gemma-4-26B-A4B-it", 3.8, 4),
    "g_e4b": ("google/gemma-4-E4B-it", 4.5, 4),
    "g_big": ("google/gemma-4-31B-it", 30.7, 1),
    "q_moe": ("Qwen/Qwen3.6-35B-A3B", 3.0, 4),
    "q_big": ("Qwen/Qwen3.6-27B", 27.0, 1),
}
PAIRS = [("g_moe", "g_big"), ("q_moe", "q_big"), ("g_e4b", "g_big")]
PAT = re.compile(r"[aA]nswer [iI]s:?\s*[\s*$]*(?:\\boxed\{|\\text\{|\\mathbf\{)*\\?\(?\s*([A-J])\b")


def ws(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def text_hash(question):
    return hashlib.sha256(ws(question)[:120].encode()).hexdigest()[:16]


def read_ids(path):
    return [(int(a), h) for a, h in (l.split() for l in open(path) if l.strip())]


def prompt(question, options):
    opts = "\n".join(f"{LETTERS[i]}. {o.strip()}" for i, o in enumerate(options))
    return (f"{question.strip()}\n\nOptions:\n{opts}\n\nThink step by step, then finish your reply with "
            "one line of the form \"The answer is (X)\", where X is the letter of the correct option.")


def answer(text, finish):
    """Last 'answer is (X)' of a finished reply; None if the reply was cut or holds no letter."""
    if finish == "length":
        return None
    m = PAT.findall(text or "")
    return m[-1] if m else None


def read_jsonl(path):
    """Complete lines of a jsonl file; a line cut by an interruption is ignored."""
    out = []
    if Path(path).exists():
        for l in open(path, encoding="utf-8"):
            try:
                out.append(json.loads(l))
            except json.JSONDecodeError:
                pass
    return out

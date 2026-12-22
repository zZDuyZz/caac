"""Confirmation run of the baselines behind the table of standard rules: bl_w1.py and bl_w2.py unchanged, with the fresh seed tags of the v3-11 confirmation ('bl3', 'BL3').
Usage: python bl_confirm.py w1 REPS OUT.json [workers]   |   python bl_confirm.py w2 POOLS_M4 MAP_REL38.jsonl OUT_DIR [workers]"""
import sys
import bl_w1 as W1, bl_w2 as W2
_draw, _seed = W1.draw, W2.seed_of
def draw(name, n, rep, tag="bl3"):
    return _draw(name, n, rep, tag=tag)
def seed_of(*p):
    return _seed("BL3", *p[1:]) if p and p[0] == "BL" else _seed(*p)
W1.draw, W2.seed_of = draw, seed_of      # workers are forked after this line and inherit it
if __name__ == "__main__":
    which = sys.argv.pop(1)
    (W1 if which == "w1" else W2).main()

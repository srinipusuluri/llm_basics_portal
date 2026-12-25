# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 44: Evaluating fine-tuned models
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 44 in the sidebar)
# Run locally: python 04_llm_fine_tuning/04_11_evaluating_fine_tuned_models.py   (needs only NumPy: pip install -r requirements.txt)
import json, re
from collections import Counter

tests = [
    {"q": "Extract the city: 'Ship to Dallas, TX'", "gold": '{"city": "Dallas"}'},
    {"q": "Extract the city: 'Deliver in Austin please'", "gold": '{"city": "Austin"}'},
    {"q": "Extract the city: 'Our Frisco office'", "gold": '{"city": "Frisco"}'},
    {"q": "Extract the city: 'Send it to Plano'", "gold": '{"city": "Plano"}'},
]
base_out = ["The city is Dallas.", '{"city": "Austin"}', "Frisco", '{"city": "Plano, TX"}']
ft_out   = ['{"city": "Dallas"}', '{"city": "Austin"}', '{"city": "Frisco"}', '{"city": "Plano TX"}']

def norm(s):
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()

def exact(pred, gold):
    return float(pred.strip() == gold.strip())

def f1(pred, gold):
    p, g = norm(pred), norm(gold)
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)

def valid_json(pred):
    try:
        return float("city" in json.loads(pred))
    except Exception:
        return 0.0

for name, outs in [("base", base_out), ("fine-tuned", ft_out)]:
    em = sum(exact(o, t["gold"]) for o, t in zip(outs, tests)) / len(tests)
    f = sum(f1(o, t["gold"]) for o, t in zip(outs, tests)) / len(tests)
    js = sum(valid_json(o) for o in outs) / len(tests)
    print(f"{name:11} exact match {em:.2f} | token F1 {f:.2f} | valid JSON {js:.2f}")

wins = sum(f1(a, t["gold"]) > f1(b, t["gold"]) for a, b, t in zip(ft_out, base_out, tests))
ties = sum(f1(a, t["gold"]) == f1(b, t["gold"]) for a, b, t in zip(ft_out, base_out, tests))
print(f"pairwise: fine-tuned wins {wins}, ties {ties}, loses {len(tests) - wins - ties}")

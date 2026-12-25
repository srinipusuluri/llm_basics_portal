# -*- coding: utf-8 -*-
# LLM Zero-to-Practice · lesson 34: When to fine-tune (and when not to)
# Live lesson: https://srinipusuluri.github.io/llm_basics_portal/  (open lesson 34 in the sidebar)
# Run locally: python 04_llm_fine_tuning/04_01_when_to_fine_tune.py   (needs only NumPy: pip install -r requirements.txt)
def recommend(case):
    if not case["prompting_tried"]:
        return "Start with prompting: write clear instructions and 2-3 examples first."
    reasons = []
    if case["needs_private_or_changing_facts"]:
        reasons.append("RAG (the knowledge lives in documents that change)")
    if case["needs_strict_format_or_style"] or case["narrow_repeated_task"]:
        reasons.append("fine-tuning (the problem is behaviour, not knowledge)")
    if case["needs_cheaper_or_faster_model"]:
        reasons.append("fine-tune a smaller model on outputs of a bigger one (distillation)")
    if not reasons:
        return "Better prompts or a stronger base model are probably enough."
    if case["labelled_examples"] < 200 and any("fine-tun" in r for r in reasons):
        reasons.append(f"but collect more data first: {case['labelled_examples']} examples is thin")
    return " + ".join(reasons)

cases = {
    "HR policy chatbot": dict(prompting_tried=True, needs_private_or_changing_facts=True,
        needs_strict_format_or_style=False, narrow_repeated_task=False,
        needs_cheaper_or_faster_model=False, labelled_examples=0),
    "Support ticket router": dict(prompting_tried=True, needs_private_or_changing_facts=False,
        needs_strict_format_or_style=True, narrow_repeated_task=True,
        needs_cheaper_or_faster_model=True, labelled_examples=5000),
    "Brand-voice writer": dict(prompting_tried=True, needs_private_or_changing_facts=False,
        needs_strict_format_or_style=True, narrow_repeated_task=False,
        needs_cheaper_or_faster_model=False, labelled_examples=120),
    "New idea, day one": dict(prompting_tried=False, needs_private_or_changing_facts=True,
        needs_strict_format_or_style=True, narrow_repeated_task=True,
        needs_cheaper_or_faster_model=False, labelled_examples=0),
}
for name, case in cases.items():
    print(f"{name:22} -> {recommend(case)}")

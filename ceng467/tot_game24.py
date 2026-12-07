# CENG467 HW1 - Student: Refia Müleyke Kılıç
"""Tree of Thoughts BFS for Game of 24 (implemented from scratch; official repo used as reference).

Thought = one arithmetic step "a op b = c (left: ...)". Depth 3 + one final step.
Generator = propose prompt (one call lists several next steps).
Evaluator = value prompt sampled 3x at T=0.7, sure/likely/impossible -> 20/1/0.001, summed.
Search = BFS keeping the best b states per level.
The model does ALL reasoning: the remaining numbers of a child are taken verbatim from the model's
"(left: ...)" text; Python never checks arithmetic or remaining numbers inside the search."""

from oe_eval.ceng467 import game24_core as G
from oe_eval.ceng467.common import CallSpec


def bfs_search(doc: dict, b: int = 5, n_eval: int = 3):
    x = doc["puzzle"]
    nodes = []  # node log
    root = {"id": 0, "parent": None, "depth": 0, "thought": None, "steps": "", "left": x,
            "eval_outputs": None, "verdicts": None, "value": None, "kept": True}
    nodes.append(root)
    frontier = [root]
    for depth in range(1, 4):
        # ---- generation: propose next steps for every kept state
        specs = [CallSpec("g24_propose", G.propose_messages(s["left"]), n=1,
                          prompt_vars={"numbers": s["left"], "node": s["id"]}) for s in frontier]
        outs = yield specs
        children = []
        for s, o in zip(frontier, outs):
            s["propose_output"] = o[0]
            for step, left in G.parse_proposals(o[0]):
                children.append({"id": len(nodes), "parent": s["id"], "depth": depth, "thought": step,
                                 "steps": s["steps"] + step + "\n", "left": left, "kept": False})
                nodes.append(children[-1])
        if not children:
            frontier = []
            break
        # ---- evaluation: value prompt, 3 samples; duplicates of the same partial output get 0
        seen, specs, spec_of = set(), [], []
        for c in children:
            if c["steps"] in seen:
                spec_of.append(None)
                continue
            seen.add(c["steps"])
            spec_of.append(len(specs))
            specs.append(CallSpec("g24_value", G.value_messages(c["left"]), n=n_eval,
                                  prompt_vars={"numbers": c["left"], "node": c["id"]}, cacheable=True))
        outs = yield specs
        for c, si in zip(children, spec_of):
            if si is None:
                c["value"], c["verdicts"], c["eval_outputs"], c["duplicate"] = 0.0, None, None, True
            else:
                c["value"], c["verdicts"] = G.value_from_outputs(outs[si])
                c["eval_outputs"] = outs[si]
        # ---- selection: greedy top-b (stable sort keeps model's proposal order on ties)
        order = sorted(range(len(children)), key=lambda i: -children[i]["value"])[:b]
        frontier = [children[i] for i in order]
        for c in frontier:
            c["kept"] = True

    finals = []
    if frontier:
        # ---- final step: CoT prompt + steps so far -> "Answer: ..."
        specs = []
        for s in frontier:
            msgs, prefix = G.final_step_messages(x, s["steps"])
            specs.append(CallSpec("g24_final", msgs, assistant_prefix=prefix, n=1,
                                  prompt_vars={"puzzle": x, "steps": s["steps"], "node": s["id"]}))
        outs = yield specs
        for s, o in zip(frontier, outs):
            text = o[0]
            expr = G.extract_expression(text)
            finals.append({"id": len(nodes), "parent": s["id"], "depth": 4, "thought": (text.strip().split("\n")
                           or [""])[0], "steps": s["steps"] + text.strip(), "expr": expr, "kept": False})
            nodes.append(finals[-1])
        # ---- rate the final answers with the last-step value prompt (3 samples)
        specs, idx = [], []
        for i, f in enumerate(finals):
            if f["expr"] is None:  # no 'Answer' line -> value 0 (as in the official code)
                f["value"], f["verdicts"], f["eval_outputs"] = 0.0, None, None
                continue
            idx.append(i)
            specs.append(CallSpec("g24_value_last", G.value_last_messages(x, f"{f['expr']} = 24"), n=n_eval,
                                  prompt_vars={"puzzle": x, "answer": f["expr"], "node": f["id"]}, cacheable=True))
        outs = yield specs
        for i, o in zip(idx, outs):
            finals[i]["value"], finals[i]["verdicts"] = G.value_from_outputs(o)
            finals[i]["eval_outputs"] = o
        order = sorted(range(len(finals)), key=lambda i: -finals[i]["value"])
        finals = [finals[i] for i in order]
        if finals:
            finals[0]["kept"] = True

    # scoring of the final answers only (checker is NOT used to choose the answer)
    for f in finals:
        f["correct"] = G.check_expression(f["expr"], x)["correct"]
    top = finals[0] if finals else None
    continuation = (top["steps"] if top else "")
    if top and top["expr"] and "Answer:" not in continuation:
        continuation += f"\nAnswer: {top['expr']} = 24"
    return {
        "doc_id": doc["id"], "puzzle": x, "b": b,
        "continuation": "Steps:\n" + continuation,
        "top_expr": top["expr"] if top else None,
        "top_correct": bool(top and top["correct"]),
        "any_correct": any(f["correct"] for f in finals),
        "final_candidates": [{"expr": f["expr"], "value": f["value"], "correct": f["correct"]} for f in finals],
        "nodes": nodes,
    }

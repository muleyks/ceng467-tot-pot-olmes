# CENG467 HW1 - Student: Refia Müleyke Kılıç
"""Tree of Thoughts DFS (with pruning and backtracking) for 5x5 Mini Crosswords.

Thought = fill one word (h1..h5 / v1..v5). State = partial grid + remaining clues.
Generator = propose prompt sampled 8x; confidences (certain 1, high .5, medium .2, low .1) are summed
per candidate; candidates are tried in that order, at most 3 per state, skipping candidates that
conflict with letters already placed.
Evaluator = for each clue with >=2 letters placed (filled or not): sure/maybe/impossible; a state is a
dead end if ANY clue is 'impossible' (pruned).
Search = DFS, limit of 100 visited states (each new state = one step). Output = first state that
reaches the largest number of filled words (no gold used). The '+best state' oracle is reported
separately and is clearly marked as an oracle."""
from oe_eval.ceng467 import crosswords_core as C
from oe_eval.ceng467.common import CallSpec


def dfs_search(doc: dict, max_steps: int = 100, max_per_state: int = 3, prune: bool = True,
               backtrack: bool = True, n_propose: int = 8):
    clues, gold = doc["clues"], doc["gold"]
    board0, status0 = ["_"] * 25, [0] * 10
    root = {"id": 0, "parent": None, "depth": 0, "action": None, "board": "".join(board0), "filled": 0,
            "count": None, "pruned": False}
    nodes = [root]
    stats = {"backtracks": 0, "pruned": 0, "conflict_skips": 0, "limit_hit": False}

    def propose(board, status):
        obs = C.render_obs(clues, board, status)
        outs = yield [CallSpec("cw_propose", C.propose_messages(obs), n=n_propose,
                               prompt_vars={"game": doc["game"], "board": "".join(board), "status": status},
                               cacheable=True)]
        scores = {}
        for o in outs[0]:
            for cand, sc in C.parse_proposals(o):
                scores[cand] = scores.get(cand, 0.0) + sc
        return scores, outs[0]

    def evaluate(board):
        ans = C.get_ans(board)
        specs, which = [], []
        for i in range(10):
            if ans[i].count("_") >= 4:  # needs at least two letters placed
                continue
            line = C.value_line(clues[i], ans[i])
            specs.append(CallSpec("cw_value", C.value_messages(line), n=1, prompt_vars={"line": line},
                                  cacheable=True))
            which.append(i)
        outs = yield specs
        count = {"sure": 0, "maybe": 0, "impossible": 0}
        details = []
        for i, o in zip(which, outs):
            v = C.parse_value(o[0])
            if v in count:
                count[v] += 1
            name = f"h{i + 1}" if i < 5 else f"v{i - 4}"
            details.append({"clue": name, "pattern": ans[i], "verdict": v, "output": o[0]})
        return count, details

    def rec(node, board, status, depth):
        scores, raw = yield from propose(board, status)
        ranked = sorted(scores, key=scores.get, reverse=True)
        node["candidates"] = [(a, round(scores[a], 2)) for a in ranked[:15]]
        node["propose_outputs"] = raw
        tried = 0
        for action in ranked:
            if len(nodes) - 1 >= max_steps:
                stats["limit_hit"] = True
                return
            nb, ns, ok = C.step(board, status, action)
            if not ok:
                continue
            if any(s == 2 for s in ns):  # conflicts with letters already placed
                stats["conflict_skips"] += 1
                continue
            tried += 1
            if tried > max_per_state:
                break
            if tried > 1:
                stats["backtracks"] += 1  # we came back to this state to try the next word
            count, det = yield from evaluate(nb)
            child = {"id": len(nodes), "parent": node["id"], "depth": depth + 1, "action": action,
                     "board": "".join(nb), "filled": C.n_filled_words(nb), "count": count, "evals": det,
                     "pruned": bool(prune and count["impossible"] > 0)}
            nodes.append(child)
            if child["pruned"]:
                stats["pruned"] += 1
            elif child["filled"] < 10 and depth + 1 < 10:
                yield from rec(child, nb, ns, depth + 1)
            if not backtrack:
                return

    yield from rec(root, board0, status0, 0)

    # ---- output selection (no gold): first state with the largest number of filled words
    best_filled = max(n["filled"] for n in nodes)
    out_node = next(n for n in nodes if n["filled"] == best_filled)
    board = list(out_node["board"])
    sc = C.grid_scores(board, gold)
    # ---- '+best state' ORACLE (uses gold) - reported separately, never used as our answer
    oracle = max(nodes, key=lambda n: C.grid_scores(list(n["board"]), gold)["word"])
    osc = C.grid_scores(list(oracle["board"]), gold)
    return {
        "doc_id": doc["id"], "game": doc["game"],
        "continuation": C.board_to_text(board),
        "output_node": out_node["id"], "scores": sc,
        "oracle_node": oracle["id"], "oracle_letter": osc["letter"], "oracle_word": osc["word"],
        "oracle_game": osc["game"], "n_states": len(nodes) - 1, "stats": stats, "nodes": nodes,
        "settings": {"max_steps": max_steps, "max_per_state": max_per_state, "prune": prune,
                     "backtrack": backtrack, "n_propose": n_propose},
    }

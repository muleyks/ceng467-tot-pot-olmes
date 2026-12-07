# CENG467 HW1 - Student: Refia Müleyke Kılıç
"""Aggregates all runs into report tables (REPORT/), plots (FIGURES/) and curated logs (LOGS/).

  python -m oe_eval.ceng467.analyze --out outputs --sub SUBMISSION

Files produced (names map to report questions):
  REPORT/Q5_part1_results.md, REPORT/Q6_extraction_failures.md, REPORT/Q8_cost_table.md,
  REPORT/Q11_pot_comparison.md, REPORT/Q13_paper_comparison.md
  FIGURES/Q4_game24_cotsc_acc_vs_k.png, FIGURES/Q4_crosswords_cotsc_acc_vs_k.png,
  FIGURES/Q8_game24_tot_breadth_acc_vs_cost.png, FIGURES/Q8_game24_acc_vs_tokens.png,
  FIGURES/Q8_crosswords_acc_vs_tokens.png, FIGURES/Q11_pot_vs_search.png, FIGURES/Q14_game24_failure_steps.png
  LOGS/Q14_game24_error_analysis_<model>.txt, LOGS/Q15_dfs_trace_<model>_game<k>.txt,
  LOGS/Q12_pot_examples_<model>.txt, LOGS/all_summaries.json, LOGS/runs/... (metrics + log excerpts)
The checker / brute-force solver are used here ONLY for post-hoc analysis."""
import os

os.environ["MPLBACKEND"] = "Agg"  # Colab sets an inline backend that does not work in a subprocess
import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import statistics as stats
from collections import Counter, defaultdict

from oe_eval.ceng467 import crosswords_core as CW
from oe_eval.ceng467 import game24_core as G
from oe_eval.ceng467.common import load_json, load_jsonl, save_json

PAPER = {
    "game24": {"IO": 7.3, "CoT": 4.0, "CoT-SC (k=100)": 9.0, "ToT b=1": 45.0,
               "ToT b=5 (any of 5, paper)": 74.0, "ToT b=5 (any of 5, authors' rerun)": 69.0,
               "ToT b=5 (top-1, authors' rerun)": 62.0},
    "crosswords": {"IO": (38.7, 14.0, 0.0), "CoT": (40.6, 15.6, 1.0), "ToT": (78.0, 60.0, 20.0),
                   "ToT -backtrack": (54.6, 20.0, 5.0), "ToT +best state (oracle)": (82.4, 67.5, 35.0)},
}


def ms(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "n/a"
    if len(vals) == 1:
        return f"{100 * vals[0]:.1f}"
    return f"{100 * stats.mean(vals):.1f} ± {100 * stats.stdev(vals):.1f}"


def load_runs(out_root):
    runs = []
    for p in glob.glob(os.path.join(out_root, "*", "*", "summary.json")):
        s = load_json(p)
        s["_dir"] = os.path.dirname(p)
        s["_model"] = os.path.basename(os.path.dirname(os.path.dirname(p)))
        runs.append(s)
    return runs


def by(runs, **kw):
    return [r for r in runs if all(r.get(k) == v for k, v in kw.items())]


def m(r, key):
    return r["metrics"].get(key, r["metrics"].get("extra_metrics", {}).get(key))


# ---------------------------------------------------------------------------
# Q5 / Q6 / Q4 / Q8 / Q13
# ---------------------------------------------------------------------------
def part1_tables(runs, models, rep):
    L = ["# Q5 - Part 1 results (mean ± std over 3 seeds; accuracy in %)\n"]
    F = ["# Q6 - Extraction failures (separate from wrong answers)\n",
         "| model | run | seed | failures / samples | rate | Game24: no 'Answer:' line at all | "
         "Crosswords: outputs not in the 5x5 letter format (scored as wrong, not failures) |",
         "|---|---|---|---|---|---|---|"]
    for mdl in models:
        L.append(f"\n## {mdl}\n\n### Game of 24 (100 test puzzles)\n")
        L.append("| method | accuracy (mean single sample) | accuracy (sample 0) | maj@1 | maj@5 | maj@10 | maj@20 |"
                 " pass@20 (oracle) |\n|---|---|---|---|---|---|---|---|")
        for meth, label in (("io", "IO"), ("cot", "CoT / CoT-SC")):
            rs = [r for r in runs if r["_model"] == mdl and r.get("bench") == "game24" and r.get("method") == meth]
            if not rs:
                continue
            row = [label, ms([m(r, "acc_mean") for r in rs]), ms([m(r, "acc_first") for r in rs])]
            row += [ms([m(r, f"maj@{k}") for r in rs]) for k in (1, 5, 10, 20)]
            row += [ms([m(r, "pass@20") for r in rs])]
            L.append("| " + " | ".join(row) + " |")
        L.append("\n### Mini Crosswords (20 test games): letter / word / game\n")
        L.append("| method | mean single sample | sample 0 | maj@5 (per cell) | maj@10 (per cell) |\n|---|---|---|---|---|")
        for meth, label in (("io", "IO"), ("cot", "CoT / CoT-SC")):
            rs = [r for r in runs if r["_model"] == mdl and r.get("bench") == "mini_crosswords" and r.get("method") == meth]
            if not rs:
                continue

            def trip(fmt):
                return " / ".join(ms([m(r, fmt.format(l)) for r in rs]) for l in ("letter", "word", "game"))

            L.append(f"| {label} | {trip('{}_mean')} | {trip('{}_first')} | {trip('{}_maj@5')} | {trip('{}_maj@10')} |")
        for r in runs:
            if r["_model"] == mdl and (r.get("method") in ("io", "cot") or str(r.get("method", "")).startswith("cotsc")):
                nf, ns = m(r, "n_extract_fail"), m(r, "n_samples")
                if ns:
                    na, fv = m(r, "n_no_answer"), m(r, "n_format_violation")
                    F.append(f"| {mdl} | {r['run']} | {r['seed']} | {int(nf)} / {int(ns)} | {100 * nf / ns:.2f}% | "
                             f"{'' if na is None else int(na)} | {'' if fv is None else int(fv)} |")
        # matched CoT-SC
        for r in runs:
            if r["_model"] == mdl and str(r.get("method", "")).startswith("cotsc_matched"):
                k = r["repeats"]
                if r["bench"] == "game24":
                    L.append(f"\nCoT-SC at ToT-matched budget (Game24, k={k}): maj@{k} = {ms([m(r, f'maj@{k}')])}%, "
                             f"tokens/inst = {r['tokens_per_inst']:.0f}")
                else:
                    L.append(f"\nCoT-SC at ToT-matched budget (Crosswords, k={k}): letter/word/game maj@{k} = " +
                             " / ".join(ms([m(r, f'{l}_maj@{k}')]) for l in ("letter", "word", "game")) +
                             f", tokens/inst = {r['tokens_per_inst']:.0f}")
    F.append("\nThreshold: extraction failures should be < 2% of samples.")
    open(os.path.join(rep, "Q5_part1_results.md"), "w").write("\n".join(L) + "\n")
    open(os.path.join(rep, "Q6_extraction_failures.md"), "w").write("\n".join(F) + "\n")


def plot_q4(runs, models, figs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for bench, ks, keys, fname in (("game24", [1, 5, 10, 20], ["maj@{}"], "Q4_game24_cotsc_acc_vs_k.png"),
                                   ("mini_crosswords", [1, 5, 10], ["letter_maj@{}", "word_maj@{}", "game_maj@{}"],
                                    "Q4_crosswords_cotsc_acc_vs_k.png")):
        fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 4), squeeze=False)
        for ax, key in zip(axes[0], keys):
            for mdl in models:
                rs = [r for r in runs if r["_model"] == mdl and r.get("bench") == bench and r.get("method") == "cot"]
                if not rs:
                    continue
                kk = [k for k in ks if all(m(r, key.format(k)) is not None for r in rs)]
                ys = [[m(r, key.format(k)) for r in rs] for k in kk]
                mu = [100 * stats.mean(y) for y in ys]
                sd = [100 * (stats.stdev(y) if len(y) > 1 else 0) for y in ys]
                ax.errorbar(kk, mu, yerr=sd, marker="o", capsize=4, label=mdl)
            ax.set_xlabel("k (number of sampled chains)")
            ax.set_ylabel("accuracy (%)")
            ax.set_xticks(ks)
            ax.set_title(f"{bench}: CoT-SC {key.replace('@{}', '').replace('_maj', '')} vs k")
            ax.grid(alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(figs, fname), dpi=130)
        plt.close(fig)


def cost_rows(runs, mdl, bench):
    """(label, tokens/inst, accuracy, calls/inst, in/inst, out/inst, elapsed_s) incl. CoT-SC@k from k=20 runs."""
    rows = []
    for meth in ("io", "cot"):
        rs = [r for r in runs if r["_model"] == mdl and r.get("bench") == bench and r.get("method") == meth]
        if not rs:
            continue
        ps_in = stats.mean(r["per_sample_in_tokens"] for r in rs)
        ps_out = stats.mean(r["per_sample_out_tokens"] for r in rs)
        el = stats.mean(r["elapsed_s"] / r["repeats"] for r in rs)  # per-sample share of the run time
        if meth == "io":
            a = stats.mean(m(r, "acc_mean" if bench == "game24" else "word_mean") for r in rs)
            rows.append(("IO (1 sample)", ps_in + ps_out, a, 1, ps_in, ps_out, el))
        else:
            a = stats.mean(m(r, "acc_mean" if bench == "game24" else "word_mean") for r in rs)
            rows.append(("CoT (1 sample)", ps_in + ps_out, a, 1, ps_in, ps_out, el))
            for k in ([5, 10, 20] if bench == "game24" else [5, 10]):
                key = f"maj@{k}" if bench == "game24" else f"word_maj@{k}"
                if any(m(r, key) is None for r in rs):
                    continue
                a = stats.mean(m(r, key) for r in rs)
                rows.append((f"CoT-SC k={k}", k * (ps_in + ps_out), a, k, k * ps_in, k * ps_out, k * el))
    for r in runs:
        if r["_model"] != mdl or r.get("bench") != bench:
            continue
        meth = str(r.get("method"))
        if meth.startswith("cotsc_matched"):
            k = r["repeats"]
            a = m(r, f"maj@{k}") if bench == "game24" else m(r, f"word_maj@{k}")
            rows.append((f"CoT-SC k={k} (ToT-matched)", r["tokens_per_inst"], a, r["calls_per_inst"],
                         r["in_tokens_per_inst"], r["out_tokens_per_inst"], r["elapsed_s"]))
        elif "tot" in meth:
            a = m(r, "acc_first") if bench == "game24" else m(r, "word_first")
            rows.append((meth.replace("game24_", "").replace("crosswords_", ""), r["tokens_per_inst"], a,
                         r["calls_per_inst"], r["in_tokens_per_inst"], r["out_tokens_per_inst"], r["elapsed_s"]))
    return rows


def q8_tables_and_plots(runs, models, rep, figs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    L = ["# Q8 - ToT results and cost accounting\n",
         "Cost per instance. 'calls' = generation requests (one sample = one call). Input tokens count the FULL "
         "prompt of every call (no discount for vLLM prefix caching). Elapsed = wall-clock of the whole run "
         "(for CoT-SC@k derived from the k=20 run: k x per-sample share).\n"]
    for mdl in models:
        for bench in ("game24", "mini_crosswords"):
            rows = cost_rows(runs, mdl, bench)
            if not rows:
                continue
            L.append(f"\n## {mdl} - {bench}\n")
            L.append("| method | accuracy % | calls/inst | input tok/inst | output tok/inst | total tok/inst | "
                     "elapsed (s) |\n|---|---|---|---|---|---|---|")
            for lab, tok, a, c, i, o, e in rows:
                L.append(f"| {lab} | {100 * a:.1f} | {c:.1f} | {i:.0f} | {o:.0f} | {tok:.0f} | {e:.0f} |")
            tot = [r for r in runs if r["_model"] == mdl and r.get("bench") == bench and "tot" in str(r.get("method"))]
            for r in tot:
                extra = ""
                if bench == "game24":
                    extra = (f"top-1 acc {100 * m(r, 'acc_first'):.1f}%, any-of-b (oracle) "
                             f"{100 * (m(r, 'tot_any_correct') or 0):.1f}%")
                else:
                    extra = ("letter/word/game = " + " / ".join(f"{100 * m(r, l + '_first'):.1f}" for l in
                                                                ("letter", "word", "game")) +
                             "; +best state (oracle) = " + " / ".join(f"{100 * (m(r, 'oracle_' + l) or 0):.1f}" for l in
                                                                     ("letter", "word", "game")) +
                             f"; avg states {r.get('avg_states_visited', 0):.1f}, backtracks "
                             f"{r.get('avg_backtracks', 0):.1f}, pruned {r.get('avg_pruned', 0):.1f}")
                L.append(f"\n- {r['method']}: {extra}; cache hits {r['cache_hits_total']} "
                         f"(calls {r['calls_total']}); elapsed {r['elapsed_s']:.0f}s")
    open(os.path.join(rep, "Q8_cost_table.md"), "w").write("\n".join(L) + "\n")

    for bench, fname, ylab in (("game24", "Q8_game24_acc_vs_tokens.png", "success rate (%)"),
                               ("mini_crosswords", "Q8_crosswords_acc_vs_tokens.png", "word accuracy (%)")):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        any_pts = False
        for mi, mdl in enumerate(models):
            rows = cost_rows(runs, mdl, bench)
            for lab, tok, a, *_ in rows:
                any_pts = True
                mk = "*" if "tot" in lab else ("s" if "CoT-SC" in lab else "o")
                ax.scatter(tok, 100 * a, marker=mk, s=70, color=f"C{mi}", label=None)
                ax.annotate(lab, (tok, 100 * a), fontsize=7, xytext=(3, 3), textcoords="offset points")
            ax.scatter([], [], color=f"C{mi}", label=mdl)
        if any_pts:
            ax.set_xscale("log")
        ax.set_xlabel("tokens per instance (input + output, log scale)")
        ax.set_ylabel(ylab)
        ax.set_title(f"{bench}: accuracy vs. cost (o=IO/CoT, s=CoT-SC, *=ToT)")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(figs, fname), dpi=130)
        plt.close(fig)

    # breadth ablation b in {1,3,5}
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for mi, mdl in enumerate(models):
        pts = []
        for b in (1, 3, 5):
            rs = [r for r in runs if r["_model"] == mdl and r.get("method") == f"game24_tot_b{b}"]
            if rs:
                pts.append((b, rs[0]["tokens_per_inst"], m(rs[0], "acc_first"), m(rs[0], "tot_any_correct") or 0))
        if not pts:
            continue
        ax.plot([p[1] for p in pts], [100 * p[2] for p in pts], "-o", color=f"C{mi}", label=f"{mdl} top-1")
        ax.plot([p[1] for p in pts], [100 * p[3] for p in pts], "--^", color=f"C{mi}", label=f"{mdl} any-of-b (oracle)")
        for b, t, a1, _ in pts:
            ax.annotate(f"b={b}", (t, 100 * a1), fontsize=8, xytext=(3, -10), textcoords="offset points")
    ax.set_xlabel("tokens per instance")
    ax.set_ylabel("success rate (%)")
    ax.set_title("Game of 24 ToT: breadth b vs. cost")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(figs, "Q8_game24_tot_breadth_acc_vs_cost.png"), dpi=130)
    plt.close(fig)


def q13_table(runs, models, rep):
    L = ["# Q13 - Paper (GPT-4) vs. this reproduction\n", "## Game of 24 (success %)\n",
         "| setting | paper | " + " | ".join(models) + " |", "|---|---|" + "---|" * len(models)]

    def g(mdl, method, key, seedavg=True):
        rs = [r for r in runs if r["_model"] == mdl and r.get("method") == method and r.get("bench", "game24") == "game24"]
        return ms([m(r, key) for r in rs]) if rs else "n/a"

    rows = [("IO (mean single sample)", PAPER["game24"]["IO"], lambda mdl: g(mdl, "io", "acc_mean")),
            ("CoT (mean single sample)", PAPER["game24"]["CoT"], lambda mdl: g(mdl, "cot", "acc_mean")),
            ("CoT-SC (paper k=100; ours k=20)", PAPER["game24"]["CoT-SC (k=100)"], lambda mdl: g(mdl, "cot", "maj@20")),
            ("ToT b=1", PAPER["game24"]["ToT b=1"], lambda mdl: g(mdl, "game24_tot_b1", "acc_first")),
            ("ToT b=5 top-1 (authors' rerun 62)", 62.0, lambda mdl: g(mdl, "game24_tot_b5", "acc_first")),
            ("ToT b=5 any-of-5 (oracle; paper 74, rerun 69)", 74.0,
             lambda mdl: g(mdl, "game24_tot_b5", "tot_any_correct"))]
    for lab, pv, f in rows:
        L.append(f"| {lab} | {pv} | " + " | ".join(f(mdl) for mdl in models) + " |")
    L += ["\n## Mini Crosswords (letter / word / game %)\n",
          "| setting | paper | " + " | ".join(models) + " |", "|---|---|" + "---|" * len(models)]

    def c(mdl, method, pref):
        rs = [r for r in runs if r["_model"] == mdl and r.get("method") == method and r.get("bench") == "mini_crosswords"]
        if not rs:
            return "n/a"
        return " / ".join(ms([m(r, f"{pref}{l}") if pref != "oracle_" else m(r, f"oracle_{l}") for r in rs])
                          for l in ("letter", "word", "game")) if pref != "_first" else ""

    def cf(mdl, method, suffix):
        rs = [r for r in runs if r["_model"] == mdl and r.get("method") == method and r.get("bench") == "mini_crosswords"]
        if not rs:
            return "n/a"
        return " / ".join(ms([m(r, f"{l}{suffix}") for r in rs]) for l in ("letter", "word", "game"))

    def co(mdl, method):
        rs = [r for r in runs if r["_model"] == mdl and r.get("method") == method]
        if not rs:
            return "n/a"
        return " / ".join(ms([m(r, f"oracle_{l}") for r in rs]) for l in ("letter", "word", "game"))

    crow = [("IO", PAPER["crosswords"]["IO"], lambda mdl: cf(mdl, "io", "_mean")),
            ("CoT", PAPER["crosswords"]["CoT"], lambda mdl: cf(mdl, "cot", "_mean")),
            ("ToT (DFS)", PAPER["crosswords"]["ToT"], lambda mdl: cf(mdl, "crosswords_tot_dfs", "_first")),
            ("ToT -backtrack", PAPER["crosswords"]["ToT -backtrack"],
             lambda mdl: cf(mdl, "crosswords_tot_dfs_nobacktrack", "_first")),
            ("ToT +best state (oracle)", PAPER["crosswords"]["ToT +best state (oracle)"],
             lambda mdl: co(mdl, "crosswords_tot_dfs"))]
    for lab, pv, f in crow:
        L.append(f"| {lab} | {' / '.join(str(x) for x in pv)} | " + " | ".join(f(mdl) for mdl in models) + " |")
    L.append("\nNotes: paper IO/CoT crossword logs used games 0-19 (not the ToT test games); we use the same 20 "
             "test games for every method. Paper CoT number = mean single-sample success; ours likewise.")
    open(os.path.join(rep, "Q13_paper_comparison.md"), "w").write("\n".join(L) + "\n")


# ---------------------------------------------------------------------------
# Q14 - Game of 24 error analysis
# ---------------------------------------------------------------------------
STEP_PARSE = re.compile(r"^\s*([\d./]+)\s*([-+*/x×÷])\s*([\d./]+)\s*=\s*([-\d./]+)\s*\(left:\s*([^)]*)\)")


def label_chain(text, puzzle):
    """Returns (label, step_index or None, detail) for a wrong CoT/IO answer."""
    from fractions import Fraction

    sc = G.score_output(text, puzzle)
    if sc["correct"]:
        return "correct", None, ""
    remaining = Counter(Fraction(x) for x in puzzle.split())
    steps = [l for l in text.split("\n") if "left:" in l]
    for k, line in enumerate(steps[:3], 1):
        mm = STEP_PARSE.match(line.replace("**", "").strip())
        if not mm:
            return "extraction/format failure (unparsable step)", k, line
        a, op, b, c, left = mm.groups()
        try:
            a, b, c = Fraction(a), Fraction(b), Fraction(c)
        except (ValueError, ZeroDivisionError):
            return "extraction/format failure (unparsable step)", k, line
        op = {"x": "*", "×": "*", "÷": "/"}.get(op, op)
        need = Counter([a, b])
        if any(remaining[v] < n for v, n in need.items()):
            return "invalid step: reuses or invents a number", k, line
        try:
            val = {"+": a + b, "-": a - b, "*": a * b, "/": a / b if b != 0 else None}[op]
        except KeyError:
            val = None
        if val is None or val != c:
            return "arithmetic error inside a step", k, line
        remaining = remaining - need + Counter([c])
        lst = G.parse_numbers(left) or []
        if Counter(lst) != remaining:
            return "invalid step: wrong 'left' numbers", k, line
        if not G.solvable(list(remaining.elements())):
            return f"valid but dead-end step {k} (no solution from there)", k, line
    if sc["extract_fail"]:
        return "extraction or formatting failure", None, text[-120:]
    if not sc["numbers_ok"]:
        return "invalid answer: reuses or invents a number", None, sc["expr"]
    return "arithmetic error in final expression (value != 24)", None, f"{sc['expr']} = {sc['value']}"


def q14(runs, models, logs, figs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    step_counts = {}
    for mdl in models:
        out = [f"Q14 - Game of 24 error analysis ({mdl}); labels computed post-hoc with a brute-force solver.\n"]
        allc = {}
        for meth in ("io", "cot"):
            rs = [r for r in runs if r["_model"] == mdl and r.get("bench") == "game24" and r.get("method") == meth
                  and r.get("seed") == 1234] or [r for r in runs if r["_model"] == mdl and r.get("bench") == "game24"
                                                 and r.get("method") == meth]
            if not rs:
                continue
            preds = load_jsonl(glob.glob(os.path.join(rs[0]["_dir"], "*predictions.jsonl"))[0])
            PZ = G.load_puzzles()
            cnt, pos, ex = Counter(), Counter(), []
            for p in preds:
                puzzle = PZ[p["doc_id"]]["puzzle"]
                outs = p["model_output"]
                text = outs[0]["continuation"]
                lab, k, det = label_chain(text, puzzle)
                if lab == "correct":
                    continue
                cnt[lab] += 1
                pos[k] += 1
                if len(ex) < 4:
                    ex.append((puzzle, lab, k, text))
            name = "IO" if meth == "io" else "CoT (sample 0)"
            allc[name] = (cnt, pos, ex)
            if meth == "cot":  # CoT-SC: majority vote over 20
                cnt2, pos2, ex2 = Counter(), Counter(), []
                for p in preds:
                    puzzle = PZ[p["doc_id"]]["puzzle"]
                    texts = [o["continuation"] for o in p["model_output"][:20]]
                    sc = [G.score_output(t, puzzle) for t in texts]
                    voted = G.majority([G.normalize_for_vote(s["expr"]) if not s["extract_fail"] else None for s in sc])
                    if voted and G.check_expression(voted, puzzle)["correct"]:
                        continue
                    idx = next((i for i, s in enumerate(sc) if not s["extract_fail"] and
                                G.normalize_for_vote(s["expr"]) == voted), 0)
                    lab, k, det = label_chain(texts[idx], puzzle)
                    if voted is None:
                        lab = "extraction or formatting failure (all k samples)"
                    cnt2[lab] += 1
                    pos2[k] += 1
                    if len(ex2) < 4:
                        ex2.append((puzzle, lab + f" | voted: {voted}", k, texts[idx]))
                allc["CoT-SC (k=20, majority)"] = (cnt2, pos2, ex2)
        # ToT
        for b in (5, 1, 3):
            rs = [r for r in runs if r["_model"] == mdl and r.get("method") == f"game24_tot_b{b}"]
            if not rs:
                continue
            res = {r["doc_id"]: r for r in load_jsonl(os.path.join(rs[0]["_dir"], "tot_results.jsonl"))}
            nodes = {r["doc_id"]: r["nodes"] for r in load_jsonl(os.path.join(rs[0]["_dir"], "nodes.jsonl"))}
            cnt, pos, ex = Counter(), Counter(), []
            ev_err = Counter()
            for did, r in res.items():
                ns = nodes.get(did, [])
                for n in ns:  # evaluator errors on all evaluated intermediate nodes
                    if n.get("verdicts") and n["depth"] in (1, 2, 3):
                        nums = G.parse_numbers(n["left"])
                        if not nums:
                            continue
                        solv = G.solvable(nums)
                        if solv and all(v == "impossible" for v in n["verdicts"]):
                            ev_err["solvable state rated impossible (3/3)"] += 1
                        if (not solv) and "sure" in n["verdicts"]:
                            ev_err["dead-end state rated sure (>=1/3)"] += 1
                if r["top_correct"]:
                    continue
                if r["any_correct"]:
                    lab, k = "evaluator error at final step: correct candidate ranked below a wrong one", 4
                else:
                    lab, k = None, None
                    for d in (1, 2, 3):
                        kept = [n for n in ns if n["depth"] == d and n["kept"]]
                        gen = [n for n in ns if n["depth"] == d]
                        kept_ok = [n for n in kept if G.parse_numbers(n["left"]) and G.solvable(G.parse_numbers(n["left"]))]
                        gen_ok = [n for n in gen if G.parse_numbers(n["left"]) and G.solvable(G.parse_numbers(n["left"]))]
                        if not kept_ok:
                            k = d
                            if not gen:
                                lab = f"generator produced no parsable step at step {d}"
                            elif not gen_ok:
                                bad = [n for n in gen if n["thought"] and label_step(n) != "ok"]
                                lab = (f"generator: only dead-end/invalid proposals at step {d}" +
                                       (f" ({len(bad)} with arithmetic/number errors)" if bad else ""))
                            else:
                                lab = f"evaluator error: solvable state(s) at step {d} ranked below top-b"
                            break
                    if lab is None:
                        lab, k = "final step: model wrote a wrong final expression from a solvable path", 4
                cnt[lab] += 1
                pos[k] += 1
                if len(ex) < 4:
                    path = [n for n in ns if n["kept"] and n["depth"] in (1, 2, 3)]
                    ex.append((r["puzzle"], lab, k, f"top answer: {r['top_expr']} | kept states: " +
                               "; ".join(f"d{n['depth']}:{n['thought']} v={n['value']}" for n in path[:6])))
            allc[f"ToT b={b}"] = (cnt, pos, ex)
            out.append(f"ToT b={b} evaluator errors over all evaluated states: {dict(ev_err)}\n")
        for name, (cnt, pos, ex) in allc.items():
            tot = sum(cnt.values())
            out.append(f"\n==== {name}: {tot} failures ====")
            for lab, c in cnt.most_common():
                out.append(f"  {c:4d}  {lab}")
            out.append("  failure position (step 1/2/3; 4 = final step; None = no step structure): " +
                       ", ".join(f"{k}: {v}" for k, v in sorted(pos.items(), key=lambda x: str(x[0]))))
            out.append("  examples:")
            for puzzle, lab, k, text in ex:
                out.append(f"   - [{puzzle}] {lab} (step {k})\n     " + text.replace("\n", "\n     ")[:600])
            step_counts[(mdl, name)] = pos
        open(os.path.join(logs, f"Q14_game24_error_analysis_{mdl}.txt"), "w").write("\n".join(out) + "\n")
    # plot failure positions
    if step_counts:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        labels = list(step_counts)
        width = 0.8 / max(len(labels), 1)
        for i, key in enumerate(labels):
            pos = step_counts[key]
            tot = sum(pos.values()) or 1
            xs = [1, 2, 3, 4]
            ax.bar([x + i * width for x in xs], [100 * pos.get(x, 0) / tot for x in xs], width, label=f"{key[0]} {key[1]}")
        ax.set_xticks([x + 0.4 for x in [1, 2, 3, 4]])
        ax.set_xticklabels(["step 1", "step 2", "step 3", "final"])
        ax.set_ylabel("% of failures")
        ax.set_title("Game of 24: where does the chain fail?")
        ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(os.path.join(figs, "Q14_game24_failure_steps.png"), dpi=130)
        plt.close(fig)


def label_step(n):
    from fractions import Fraction

    mm = STEP_PARSE.match(n["thought"] or "")
    if not mm:
        return "unparsable"
    a, op, b, c, _ = mm.groups()
    try:
        a, b, c = Fraction(a), Fraction(b), Fraction(c)
        op = {"x": "*", "×": "*", "÷": "/"}.get(op, op)
        val = {"+": a + b, "-": a - b, "*": a * b, "/": a / b if b else None}[op]
    except Exception:
        return "unparsable"
    return "ok" if val == c else "arithmetic error"


# ---------------------------------------------------------------------------
# Q15 - crossword DFS traces
# ---------------------------------------------------------------------------
def q15(runs, models, logs, n_games=2, games=None):
    gold = {d["id"]: d for d in CW.load_games()}
    for mdl in models:
        rs = [r for r in runs if r["_model"] == mdl and r.get("method") == "crosswords_tot_dfs"]
        if not rs:
            continue
        res = {r["doc_id"]: r for r in load_jsonl(os.path.join(rs[0]["_dir"], "tot_results.jsonl"))}
        nodes = {r["doc_id"]: r["nodes"] for r in load_jsonl(os.path.join(rs[0]["_dir"], "nodes.jsonl"))}
        summary = ["Q15 summary over all 20 games (gold used ONLY for this analysis)",
                   "| game | states | backtracks | pruned | wrong prunes | gold word proposed at expanded states | "
                   "output word acc | oracle word acc |", "|---|---|---|---|---|---|---|---|"]
        scored = []
        for did, r in res.items():
            g = gold[did]["gold"]
            ns = nodes[did]
            wrong = 0
            for n in ns[1:]:
                consistent = all(c == "_" or c == gc for c, gc in zip(n["board"], g))
                n["_consistent"] = consistent
                if n["pruned"] and consistent:
                    wrong += 1
            exp_states = [n for n in ns if "candidates" in n]
            hit = 0
            for n in exp_states:
                ans_g = CW.get_ans(g)
                cur = CW.get_ans(list(n["board"]))
                cands = {a for a, _ in n["candidates"]}
                want = {(f"h{i + 1}" if i < 5 else f"v{i - 4}") + ". " + ans_g[i].lower() for i in range(10) if "_" in cur[i]}
                hit += int(bool(cands & want))
            summary.append(f"| {r['game']} | {r['n_states']} | {r['stats']['backtracks']} | {r['stats']['pruned']} | "
                           f"{wrong} | {hit}/{len(exp_states)} | {100 * r['scores']['word']:.0f} | "
                           f"{100 * r['oracle_word']:.0f} |")
            scored.append((r["stats"]["backtracks"] + r["stats"]["pruned"], did))
        pick = games or [d for _, d in sorted(scored, reverse=True)[:n_games]]
        open(os.path.join(logs, f"Q15_dfs_summary_{mdl}.md"), "w").write("\n".join(summary) + "\n")
        for did in pick:
            r, ns, g = res[did], nodes[did], gold[did]["gold"]
            out = [f"Q15 DFS trace - {mdl} - game {r['game']}  (gold grid shown for analysis only)",
                   "GOLD:\n" + "\n".join(" ".join(g[i * 5:(i + 1) * 5]) for i in range(5)),
                   f"clues: {gold[did]['clues']}",
                   f"visited states={r['n_states']} stats={r['stats']} output node={r['output_node']} "
                   f"scores={r['scores']} oracle node={r['oracle_node']} oracle word={r['oracle_word']}\n"]
            children = defaultdict(list)
            for n in ns[1:]:
                children[n["parent"]].append(n)

            def show(n, ind):
                if n["id"] != 0:
                    flag = "PRUNED" if n["pruned"] else "expand"
                    wrong = " <-- WRONG PRUNE (state consistent with gold)" if n["pruned"] and n.get("_consistent") else ""
                    ok = "gold-consistent" if n.get("_consistent") else "inconsistent with gold"
                    ev = ", ".join(f"{e['clue']}:{e['pattern']}->{e['verdict']}" for e in n.get("evals", []))
                    out.append(f"{'  ' * ind}#{n['id']} {n['action']}  filled={n['filled']} [{ok}] {flag}{wrong}")
                    out.append(f"{'  ' * ind}   board={n['board']}  eval: {ev}")
                if "candidates" in n:
                    out.append(f"{'  ' * ind}   candidates(top): {n['candidates'][:8]}")
                kids = children.get(n["id"], [])
                for j, c in enumerate(kids):
                    if j > 0:
                        out.append(f"{'  ' * (ind + 1)}<< backtrack: trying next candidate at #{n['id']}")
                    show(c, ind + 1)

            show(ns[0], 0)
            open(os.path.join(logs, f"Q15_dfs_trace_{mdl}_game{r['game']}.txt"), "w").write("\n".join(out) + "\n")


# ---------------------------------------------------------------------------
# Q11 / Q12 - PoT
# ---------------------------------------------------------------------------
def q11_q12(out_root, runs, models, rep, logs, figs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    L = ["# Q11 - PoT vs. ToT vs. CoT-SC (same puzzle subset)\n"]
    fig_rows = []
    for p in glob.glob(os.path.join(out_root, "*", "pot_*", "summary.json")):
        s = load_json(p)
        mdl = os.path.basename(os.path.dirname(os.path.dirname(p)))
        d = os.path.dirname(p)
        res = load_jsonl(os.path.join(d, "pot_results.jsonl"))
        ids = [r["doc_id"] for r in res]
        L.append(f"\n## {mdl} - {s['method']} ({s['n_instances']} instances: {ids[0]} .. {ids[-1]})\n")
        L.append("hyperparameters: " + json.dumps(s["hyperparams"]))
        L.append(f"\n- acc before update (1 sample, fixed seed): {100 * s['acc_before']:.1f}%")
        L.append(f"- acc after update (1 sample, same seed): {100 * s['acc_after']:.1f}%")
        L.append(f"- solved by any sample during PoT (checker = execution feedback): "
                 f"{100 * s['solved_any (checker-selected)']:.1f}%")
        L.append(f"- per instance: generation calls {s['gen_calls_per_inst']:.1f}, gen input tok "
                 f"{s['gen_in_tokens_per_inst']:.0f}, gen output tok {s['gen_out_tokens_per_inst']:.0f}, forward passes "
                 f"{s['fwd_passes_per_inst']:.1f}, backward passes {s['bwd_passes_per_inst']:.1f}, tokens through "
                 f"training passes {s['train_tokens_per_inst']:.0f}, optimizer steps {s['opt_steps_per_inst']:.1f}; "
                 f"total time {s['elapsed_s_total']:.0f}s")
        L.append(f"- instances whose committed answer changed after the update: {s['n_changed_after_update']}")
        if s["bench"] == "game24":
            idset = set(ids)
            for r in runs:
                if r["_model"] != mdl or r.get("bench") != "game24":
                    continue
                if r.get("method") in ("cot",) and r.get("seed") == 1234 or "tot" in str(r.get("method")) or \
                        str(r.get("method")).startswith("cotsc_matched"):
                    preds = load_jsonl(glob.glob(os.path.join(r["_dir"], "*predictions.jsonl"))[0])
                    sub = [p for p in preds if p["native_id"] in idset]
                    if not sub:
                        continue
                    if "tot" in str(r.get("method")):
                        a1 = stats.mean(p["metrics"]["acc_first"] for p in sub)
                        a2 = stats.mean(p["metrics"].get("tot_any_correct", 0) for p in sub)
                        L.append(f"- {r['method']} on the same subset: top-1 {100 * a1:.1f}%, any-of-b (oracle) "
                                 f"{100 * a2:.1f}%, tokens/inst {r['tokens_per_inst']:.0f}")
                        fig_rows.append((f"{mdl}\n{r['method']}", r["tokens_per_inst"], a1))
                    else:
                        k = r["repeats"]
                        mk = f"maj@{k}"
                        a1 = stats.mean(p["metrics"].get(mk, 0) for p in sub)
                        a2 = stats.mean(p["metrics"].get(f"pass@{k}", 0) for p in sub)
                        L.append(f"- CoT-SC k={k} ({r['method']}) on the same subset: maj@{k} {100 * a1:.1f}%, pass@{k} "
                                 f"(checker oracle) {100 * a2:.1f}%, tokens/inst "
                                 f"{r['tokens_per_inst'] if r['method'] != 'cot' else r['tokens_per_inst']:.0f}")
                        fig_rows.append((f"{mdl}\nCoT-SC k={k}", r["tokens_per_inst"], a1))
        tot_tokens = s["gen_tokens_per_inst"] + s["train_tokens_per_inst"]
        fig_rows.append((f"{mdl}\n{s['method']} (after)", tot_tokens, s["acc_after"]))
        fig_rows.append((f"{mdl}\n{s['method']} (any)", tot_tokens, s["solved_any (checker-selected)"]))
        # Q12 examples
        ch = [r for r in res if r["before"] != r["after"]]
        ch.sort(key=lambda r: -abs(r["after_reward"] - r["before_reward"]))
        ex = [f"Q12 - PoT examples ({mdl}, {s['method']}): committed answer BEFORE vs AFTER the test-time updates "
              f"(same sampling seed for both). {len(ch)}/{len(res)} instances changed.\n"]
        for r in ch[:6]:
            ex.append("=" * 80)
            ex.append(f"instance {r['doc_id']}  rounds={r['n_rounds']}  solved_any={r['solved_any']}")
            ex.append(f"BEFORE (reward {r['before_reward']:.2f}, gold {r['before_gold']}):\n{r['before']}")
            ex.append(f"AFTER  (reward {r['after_reward']:.2f}, gold {r['after_gold']}):\n{r['after']}")
            for rd in r["rounds"]:
                up = rd.get("update", {})
                ex.append(f"  round {rd['round']}: rewards={[round(x, 2) for x in rd['rewards']]} "
                          f"updated={up.get('updated')} losses={[round(x, 4) for x in up.get('losses', [])]}")
        open(os.path.join(logs, f"Q12_pot_examples_{mdl}_{s['method']}.txt"), "w").write("\n".join(ex) + "\n")
    open(os.path.join(rep, "Q11_pot_comparison.md"), "w").write("\n".join(L) + "\n")
    if fig_rows:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for i, (lab, t, a) in enumerate(fig_rows):
            ax.scatter(t, 100 * a, s=60)
            ax.annotate(lab.replace("\n", " "), (t, 100 * a), fontsize=6, xytext=(3, 3), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xlabel("tokens per instance (PoT: generation + training-pass tokens)")
        ax.set_ylabel("success (%) on the PoT subset")
        ax.set_title("Game of 24: PoT vs. search at similar compute")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(figs, "Q11_pot_vs_search.png"), dpi=130)
        plt.close(fig)


# ---------------------------------------------------------------------------
# curated logs for the zip (<5 MB)
# ---------------------------------------------------------------------------
def curate_logs(runs, logs, discuss_g24=8, discuss_cw=3):
    save_json(os.path.join(logs, "all_summaries.json"),
              [{k: v for k, v in r.items() if not k.startswith("_")} | {"model_dir": r["_model"]} for r in runs])
    for r in runs:
        d = os.path.join(logs, "runs", r["_model"], os.path.basename(r["_dir"]))
        os.makedirs(d, exist_ok=True)
        for f in glob.glob(os.path.join(r["_dir"], "*metrics.json")) + glob.glob(os.path.join(r["_dir"], "timing.json")):
            os.system(f"cp '{f}' '{d}/'")
        # predictions: keep only first 3 sampled outputs per instance
        for f in glob.glob(os.path.join(r["_dir"], "*predictions.jsonl")):
            rows = load_jsonl(f)
            with open(os.path.join(d, os.path.basename(f)), "w") as fo:
                for p in rows:
                    p = dict(p)
                    p["model_output"] = p["model_output"][:3]
                    fo.write(json.dumps(p) + "\n")
        # ToT: node logs + call logs only for the first few instances (those discussed in Q14/Q15)
        if "tot" in str(r.get("method")):
            n = discuss_g24 if r.get("bench") == "game24" else discuss_cw
            res = load_jsonl(os.path.join(r["_dir"], "tot_results.jsonl"))
            keep = {x["doc_id"] for x in res[:n]}
            if r.get("bench") == "game24":
                keep |= set([x["doc_id"] for x in res if not x["top_correct"]][:n])
            with open(os.path.join(d, "tot_results.jsonl"), "w") as fo:
                for x in res:
                    fo.write(json.dumps(x) + "\n")
            with open(os.path.join(d, "nodes_excerpt.jsonl"), "w") as fo:
                for x in load_jsonl(os.path.join(r["_dir"], "nodes.jsonl")):
                    if x["doc_id"] in keep:
                        for nd in x["nodes"]:
                            nd.pop("propose_outputs", None)
                        fo.write(json.dumps(x) + "\n")
            with open(os.path.join(d, "calls_excerpt.jsonl"), "w") as fo:
                for i, x in enumerate(load_jsonl(os.path.join(r["_dir"], "calls.jsonl"))):
                    if x["instance"] in list(keep)[:2]:
                        fo.write(json.dumps(x) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.environ.get("CENG467_OUT", "outputs"))
    p.add_argument("--sub", default="SUBMISSION")
    p.add_argument("--q15_games", nargs="*", default=None, help="e.g. cw_0 cw_35")
    a = p.parse_args()
    rep, figs, logs = (os.path.join(a.sub, x) for x in ("REPORT", "FIGURES", "LOGS"))
    for x in (rep, figs, logs):
        os.makedirs(x, exist_ok=True)
    runs = load_runs(a.out)
    runs = [r for r in runs if not r["_model"].endswith("_dev") and not str(r.get("method", "")).startswith("pot_")]
    models = sorted({r["_model"] for r in runs})
    print("models:", models, "runs:", len(runs))
    steps = [("Q5/Q6", lambda: part1_tables(runs, models, rep)), ("Q4", lambda: plot_q4(runs, models, figs)),
             ("Q8", lambda: q8_tables_and_plots(runs, models, rep, figs)), ("Q13", lambda: q13_table(runs, models, rep)),
             ("Q14", lambda: q14(runs, models, logs, figs)), ("Q15", lambda: q15(runs, models, logs, games=a.q15_games)),
             ("Q11/Q12", lambda: q11_q12(a.out, runs, models, rep, logs, figs)),
             ("logs", lambda: curate_logs(runs, logs))]
    for name, f in steps:
        try:
            f()
            print("done", name)
        except Exception as e:  # keep going: partial results are still useful
            import traceback

            traceback.print_exc()
            print("FAILED", name, e)


if __name__ == "__main__":
    main()

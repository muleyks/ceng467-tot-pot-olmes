# CENG467 HW1 - Student: Refia Müleyke Kılıç
"""Main driver. Loads the model ONCE through the OLMES backend and runs one experiment group.

Examples (Colab):
  python -m oe_eval.ceng467.run baselines   --model qwen3-1.7b --seed 1234
  python -m oe_eval.ceng467.run tot_game24  --model qwen3-1.7b --b 1 3 5
  python -m oe_eval.ceng467.run tot_crosswords --model qwen3-1.7b            # DFS + backtracking
  python -m oe_eval.ceng467.run tot_crosswords --model qwen3-1.7b --no_backtrack
  python -m oe_eval.ceng467.run cotsc_matched --model qwen3-1.7b --bench game24 --k auto
Add --limit 5 for a quick smoke test, --dev to use prompt-development instances instead of the test set,
and --mock to test the whole pipeline on CPU without a model."""
import argparse
import copy
import glob
import datetime
import json
import os
import time

from oe_eval.ceng467 import game24_core as G24
from oe_eval.ceng467.backend import MockModel, OlmesBackend
from oe_eval.ceng467.common import (CallLogger, CallSpec, append_jsonl, load_json, load_jsonl, save_json,
                                    set_all_seeds)
from oe_eval.ceng467.scheduler import run_lockstep
from oe_eval.ceng467.tot_crosswords import dfs_search
from oe_eval.ceng467.tot_game24 import bfs_search

MODELS = {
    "olmo2-1b": "allenai/OLMo-2-0425-1B-Instruct",
    "qwen3-1.7b": "Qwen/Qwen3-1.7B",
    "qwen3-4b": "Qwen/Qwen3-4B",
    "olmo2-7b-awq": "allenai/OLMo-2-1124-7B-Instruct",  # only with enough VRAM / quantization
}
OUT_ROOT = os.environ.get("CENG467_OUT", "outputs")


# ---------------------------------------------------------------------------
# model loading through OLMES
# ---------------------------------------------------------------------------
def pick_dtype():
    try:
        import torch

        # NOTE: torch.cuda.is_bf16_supported() is True on T4 (emulated), but vLLM needs compute capability >= 8.0
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8:
            return "float16"  # e.g. Colab T4
        return "bfloat16" if torch.cuda.is_available() else "float32"
    except Exception:
        return "float16"


def build_model_config(args) -> dict:
    name = MODELS.get(args.model, args.model)
    cfg = {"model": name, "model_type": "vllm", "max_length": args.max_length, "model_path": None,
           "revision": None, "trust_remote_code": False, "chat_model": True, "dtype": args.dtype or pick_dtype(),
           "gpu_memory_utilization": args.gpu_mem, "seed": args.seed}
    if args.quantization:
        cfg["quantization"] = args.quantization
    if args.enforce_eager:
        cfg["enforce_eager"] = True
    return cfg


def load_backend_model(args, model_config):
    if args.mock:
        return MockModel(seed=args.seed)
    from oe_eval.utilities.model_utils import load_model

    cfg = dict(model_config)
    cfg["batch_size"] = "auto"
    cfg["max_batch_size"] = None
    return load_model(cfg)


def model_tag(args):
    return args.model.replace("/", "_") + ("_mock" if args.mock else "") + ("_dev" if args.dev else "")


def run_dir(args, name):
    d = os.path.join(OUT_ROOT, model_tag(args), name)
    os.makedirs(d, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# OLMES scoring + output files
# ---------------------------------------------------------------------------
def olmes_task(task_name, args, overrides=None):
    cfg = {"task_name": task_name, "limit": args.limit}
    if overrides:
        cfg.update(overrides)
    if args.dev:
        cfg.setdefault("context_kwargs", {})["dev"] = True
    return cfg


def score_and_save(task, results_for_requests, out_dir, model_config, elapsed, task_idx=0):
    from oe_eval.default_configs import MODEL_DEFAULTS
    from oe_eval.run_eval import compute_save_metrics
    from oe_eval.utils import hash_dict

    task.make_metrics()
    full_config = {
        "task_name": task.task_name,
        "task_hash": task._task_hash["hash"],
        "model_hash": hash_dict(model_config, MODEL_DEFAULTS, require_top_level_default=False)["hash"],
        "model_config": model_config,
        "task_config": copy.deepcopy(task.task_config),
        "compute_config": {"output_dir": out_dir, "num_recorded_inputs": 3},
        "processing_time": elapsed,
        "current_date": datetime.datetime.now(tz=datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "num_instances": 0,
    }
    compute_config = {"output_dir": out_dir, "num_recorded_inputs": 3, "gsheet": None}
    metrics = compute_save_metrics(task_idx, task, full_config, compute_config,
                                   [i.to_dict() for i in task._instances], results_for_requests)
    return metrics["metrics"]


def summarize(out_dir, meta, metrics, logger: CallLogger, n_inst, elapsed, extra=None):
    st = logger.stats
    s = dict(meta)
    s.update({
        "n_instances": n_inst, "metrics": metrics, "elapsed_s": round(elapsed, 1),
        "calls_total": st["calls"], "cache_hits_total": st["cache_hits"],
        "in_tokens_total": st["in_tokens"], "out_tokens_total": st["out_tokens"],
        "calls_per_inst": st["calls"] / max(n_inst, 1),
        "in_tokens_per_inst": st["in_tokens"] / max(n_inst, 1),
        "out_tokens_per_inst": st["out_tokens"] / max(n_inst, 1),
        "tokens_per_inst": (st["in_tokens"] + st["out_tokens"]) / max(n_inst, 1),
    })
    if extra:
        s.update(extra)
    save_json(os.path.join(out_dir, "summary.json"), s)
    print(json.dumps({k: v for k, v in s.items() if k != "metrics"}, indent=1))
    print("metrics:", json.dumps(metrics, indent=1)[:3000])
    return s


# ---------------------------------------------------------------------------
# Part 1: IO / CoT / CoT-SC through the OLMES task + backend (one pass, k samples per instance)
# ---------------------------------------------------------------------------
def run_sampling_baseline(args, model, model_config, task_name, repeats, run_name, method, bench):
    from oe_eval.run_eval import evaluate, load_task

    out_dir = run_dir(args, run_name)
    if os.path.exists(os.path.join(out_dir, "summary.json")) and not args.overwrite:
        print(f"[skip] {out_dir} exists (use --overwrite)")
        return load_json(os.path.join(out_dir, "summary.json"))
    ks = [k for k in ([1, 5, 10, 20] if bench == "game24" else [1, 5, 10]) if k <= repeats]
    if repeats not in ks:
        ks.append(repeats)
    cfg = olmes_task(task_name, args, {"generation_kwargs": {"repeats": repeats}, "metric_kwargs": {"ks": ks}})
    task = load_task(cfg, out_dir)
    task.download()
    task.set_model(model, model_config)
    task.build_all_requests()
    set_all_seeds(args.seed)
    t0 = time.time()
    results = evaluate(model, task._instances, task.task_config, model_config)
    elapsed = time.time() - t0
    # log every model call (one request = one call)
    logger = CallLogger(os.path.join(out_dir, "calls.jsonl"), {"run_id": run_name, "seed": args.seed})
    if os.path.exists(logger.path):
        os.remove(logger.path)
    kind = ("g24_" if bench == "game24" else "cw_") + ("io" if method == "io" else "cot")
    for r in results:
        doc = r["doc"]
        spec = CallSpec(kind, [], n=1, prompt_vars={"input": doc.get("puzzle") or doc.get("id"), "sample": r["idx"]})
        mr = r["model_resps"]
        logger.log(doc["id"], spec, [mr["continuation"]], [mr.get("context_tokens", 0)], [mr.get("num_tokens", 0)],
                   cache_hit=False)
    metrics = score_and_save(task, results, out_dir, model_config, elapsed)
    n_inst = len({r["doc_id"] for r in results})
    return summarize(out_dir, {"bench": bench, "method": method, "model": args.model, "seed": args.seed,
                               "repeats": repeats, "ks": ks, "run": run_name}, metrics, logger, n_inst, elapsed,
                     {"per_sample_in_tokens": logger.stats["in_tokens"] / max(len(results), 1),
                      "per_sample_out_tokens": logger.stats["out_tokens"] / max(len(results), 1)})


def cmd_baselines(args, model, model_config):
    s = args.seed
    todo = args.only or ["game24:io", "game24:cot", "mini_crosswords:io", "mini_crosswords:cot"]
    for t in todo:
        bench, method = t.split(":")
        reps = args.repeats or (20 if bench == "game24" else 10)
        run_sampling_baseline(args, model, model_config, t, reps, f"{bench}_{method}_seed{s}", method, bench)


def cmd_cotsc_matched(args, model, model_config):
    bench = args.bench
    if args.k == "auto":
        tot_name = "game24_tot_b5" if bench == "game24" else "crosswords_tot_dfs"
        tot = load_json(os.path.join(OUT_ROOT, model_tag(args), tot_name, "summary.json"))
        cot = load_json(os.path.join(OUT_ROOT, model_tag(args), f"{bench}_cot_seed{args.seed}", "summary.json"))
        per_sample = cot["per_sample_in_tokens"] + cot["per_sample_out_tokens"]
        k = max(1, round(tot["tokens_per_inst"] / per_sample))
        if k > args.k_cap:
            print(f"[cotsc_matched] matched k={k} capped to {args.k_cap}")
            k = args.k_cap
        print(f"[cotsc_matched] ToT tokens/inst={tot['tokens_per_inst']:.0f}, CoT tokens/sample={per_sample:.0f}"
              f" -> k={k}")
    else:
        k = int(args.k)
    run_sampling_baseline(args, model, model_config, f"{bench}:cot", k, f"{bench}_cotsc_matched_k{k}_seed{args.seed}",
                          f"cotsc_matched_k{k}", bench)


# ---------------------------------------------------------------------------
# Part 2: ToT (searches run in lock-step batches; results saved per instance -> resumable)
# ---------------------------------------------------------------------------
def _run_tot(args, model, model_config, bench, run_name, make_search, settings, chunk):
    from oe_eval.run_eval import load_task
    from oe_eval.utilities.model_results_collation import collate_results

    out_dir = run_dir(args, run_name)
    if os.path.exists(os.path.join(out_dir, "summary.json")) and not args.overwrite:
        print(f"[skip] {out_dir} exists (use --overwrite)")
        return
    res_path = os.path.join(out_dir, "tot_results.jsonl")
    nodes_path = os.path.join(out_dir, "nodes.jsonl")
    if args.overwrite:
        for p in (res_path, nodes_path, os.path.join(out_dir, "calls.jsonl"), os.path.join(out_dir, "timing.json")):
            if os.path.exists(p):
                os.remove(p)
    task = load_task(olmes_task(f"{bench}:tot", args), out_dir)
    task.download()
    task.build_all_requests()  # one (placeholder) request per instance -> gives doc order / ids
    docs = [ins.doc for ins in task._instances]
    done = {r["doc_id"]: r for r in load_jsonl(res_path)}
    todo = [d for d in docs if d["id"] not in done]
    print(f"[{run_name}] {len(done)} instances already done, {len(todo)} to go")
    logger = CallLogger(os.path.join(out_dir, "calls.jsonl"), {"run_id": run_name, "seed": args.seed})
    backend = OlmesBackend(model, logger, use_cache=not args.no_cache) if todo else None
    set_all_seeds(args.seed)
    timing = load_json(os.path.join(out_dir, "timing.json")) if os.path.exists(
        os.path.join(out_dir, "timing.json")) else {"sessions": []}
    t0 = time.time()

    def on_done(iid, result):
        nodes = result.pop("nodes")
        result["cost"] = dict(logger.per_instance.get(str(iid), {}))
        append_jsonl(nodes_path, {"doc_id": iid, "nodes": nodes})
        append_jsonl(res_path, result)
        done[iid] = result

    for c in range(0, len(todo), chunk):
        part = todo[c:c + chunk]
        run_lockstep({d["id"]: make_search(d) for d in part}, backend, on_done)
        timing_now = dict(timing)
        timing_now["sessions"] = timing["sessions"] + [time.time() - t0]
        save_json(os.path.join(out_dir, "timing.json"), timing_now)
    timing["sessions"].append(time.time() - t0)
    save_json(os.path.join(out_dir, "timing.json"), timing)
    elapsed = sum(timing["sessions"])

    # ---- OLMES output format + the SAME metric object as the baselines
    outputs = []
    for ins in task._instances:
        r = done[ins.doc["id"]]
        mr = {"continuation": r["continuation"], "num_tokens": r["cost"].get("out_tokens", 0),
              "context_tokens": r["cost"].get("in_tokens", 0), "calls": r["cost"].get("calls", 0),
              "cache_hits": r["cost"].get("cache_hits", 0)}
        if bench == "game24":
            mr["tot_any_correct"] = r["any_correct"]
        else:
            for lvl in ("letter", "word", "game"):
                mr[f"oracle_{lvl}"] = r[f"oracle_{lvl}"]
        outputs.append(mr)
    results = collate_results(task._instances, outputs)
    metrics = score_and_save(task, results, out_dir, model_config, elapsed)
    # totals from per-instance costs (robust to resumed sessions)
    agg = {"calls": 0, "cache_hits": 0, "in_tokens": 0, "out_tokens": 0}
    for r in done.values():
        for k in agg:
            agg[k] += r["cost"].get(k, 0)
    logger.stats = agg
    extra = {"settings": settings}
    if bench == "mini_crosswords":
        extra["avg_states_visited"] = sum(r["n_states"] for r in done.values()) / len(done)
        extra["avg_backtracks"] = sum(r["stats"]["backtracks"] for r in done.values()) / len(done)
        extra["avg_pruned"] = sum(r["stats"]["pruned"] for r in done.values()) / len(done)
    summarize(out_dir, {"bench": bench, "method": run_name, "model": args.model, "seed": args.seed,
                        "run": run_name}, metrics, logger, len(done), elapsed, extra)


def cmd_tot_game24(args, model, model_config):
    for b in args.b:
        _run_tot(args, model, model_config, "game24", f"game24_tot_b{b}",
                 lambda d, b=b: bfs_search(d, b=b, n_eval=3), {"b": b, "n_eval": 3}, args.chunk or 50)


def cmd_tot_crosswords(args, model, model_config):
    name = "crosswords_tot_dfs" + ("_nobacktrack" if args.no_backtrack else "") + ("_noprune" if args.no_prune else "")
    st = {"max_steps": 100, "max_per_state": 3, "prune": not args.no_prune, "backtrack": not args.no_backtrack}
    _run_tot(args, model, model_config, "mini_crosswords", name,
             lambda d: dfs_search(d, **st), st, args.chunk or 20)


def cmd_rescore(args):
    """Re-scores finished runs with the CURRENT extractor/metric (no model needed): baselines from the stored
    OLMES predictions, ToT from tot_results.jsonl. Updates predictions/metrics files and summary.json."""
    from oe_eval.run_eval import load_task
    from oe_eval.utilities.model_results_collation import collate_results

    root = os.path.join(OUT_ROOT, model_tag(args))
    for sp in sorted(glob.glob(os.path.join(root, "*", "summary.json"))):
        out_dir = os.path.dirname(sp)
        s = load_json(sp)
        bench, method = s.get("bench"), str(s.get("method"))
        if bench not in ("game24", "mini_crosswords"):
            continue
        n = s["n_instances"]
        if "tot" in method:
            task = load_task({"task_name": f"{bench}:tot", "limit": n}, out_dir)
            task.download()
            task.build_all_requests()
            done = {r["doc_id"]: r for r in load_jsonl(os.path.join(out_dir, "tot_results.jsonl"))}
            outputs = []
            for ins in task._instances:
                r = done[ins.doc["id"]]
                mr = {"continuation": r["continuation"], "num_tokens": r["cost"].get("out_tokens", 0),
                      "context_tokens": r["cost"].get("in_tokens", 0)}
                if bench == "game24":
                    for f in r.get("final_candidates", []):  # re-check finals with the current extractor
                        f["correct"] = G24.check_expression(G24._clean_expr(f["expr"]) if f["expr"] else None,
                                                            r["puzzle"])["correct"]
                    mr["tot_any_correct"] = any(f["correct"] for f in r.get("final_candidates", []))
                else:
                    for lvl in ("letter", "word", "game"):
                        mr[f"oracle_{lvl}"] = r[f"oracle_{lvl}"]
                outputs.append(mr)
        else:
            reps = s["repeats"]
            tname = f"{bench}:{'io' if method == 'io' else 'cot'}"
            task = load_task({"task_name": tname, "limit": n, "generation_kwargs": {"repeats": reps},
                              "metric_kwargs": {"ks": s["ks"]}}, out_dir)
            task.download()
            task.build_all_requests()
            pf = glob.glob(os.path.join(out_dir, "*predictions.jsonl"))[0]
            preds = {p["doc_id"]: p["model_output"] for p in load_jsonl(pf)}
            outputs = [preds[ins.doc_id][ins.idx] for ins in task._instances]
        results = collate_results(task._instances, outputs)
        s["metrics"] = score_and_save(task, results, out_dir, {"model": MODELS.get(args.model, args.model)},
                                      s.get("elapsed_s", 0))
        save_json(sp, s)
        print(f"[rescored] {os.path.basename(out_dir)}: primary={s['metrics'].get('primary_score')}, "
              f"extract_fail_rate={s['metrics'].get('extra_metrics', {}).get('extract_fail_rate')}")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["baselines", "tot_game24", "tot_crosswords", "cotsc_matched", "rescore"])
    p.add_argument("--model", default="qwen3-1.7b")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--dev", action="store_true", help="use prompt-development instances (not the test set)")
    p.add_argument("--mock", action="store_true", help="CPU mock model, for pipeline tests only")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--max_length", type=int, default=4096)
    p.add_argument("--gpu_mem", type=float, default=0.85)
    p.add_argument("--dtype", default=None)
    p.add_argument("--quantization", default=None)
    p.add_argument("--enforce_eager", action="store_true")
    p.add_argument("--only", nargs="*", help="subset of baseline tasks, e.g. game24:cot")
    p.add_argument("--repeats", type=int, default=None)
    p.add_argument("--b", type=int, nargs="*", default=[1, 3, 5])
    p.add_argument("--no_backtrack", action="store_true")
    p.add_argument("--no_prune", action="store_true")
    p.add_argument("--no_cache", action="store_true")
    p.add_argument("--chunk", type=int, default=None)
    p.add_argument("--bench", default="game24", choices=["game24", "mini_crosswords"])
    p.add_argument("--k", default="auto")
    p.add_argument("--k_cap", type=int, default=200)
    args = p.parse_args(argv)

    os.makedirs(OUT_ROOT, exist_ok=True)
    if args.cmd == "rescore":
        return cmd_rescore(args)
    model_config = build_model_config(args)
    print("model_config:", model_config)
    set_all_seeds(args.seed)
    t0 = time.time()
    model = load_backend_model(args, model_config)
    print(f"model loaded in {time.time() - t0:.1f}s")
    {"baselines": cmd_baselines, "tot_game24": cmd_tot_game24, "tot_crosswords": cmd_tot_crosswords,
     "cotsc_matched": cmd_cotsc_matched}[args.cmd](args, model, model_config)


if __name__ == "__main__":
    main()

# CENG467 HW1 - Student: Refia Müleyke Kılıç
"""Policy of Thoughts (Jiao et al., 2026) adapted to Game of 24 (and optionally Mini Crosswords).

PoT training cannot run inside OLMES, so this is a separate script (HF transformers + PEFT, GRPO
implemented directly in PyTorch). It REUSES the data, prompts and checker of the OLMES game24 /
mini_crosswords tasks (oe_eval/ceng467/*_core.py) and logs its model calls with the same CallLogger.

Per instance:
  0. fresh LoRA adapter (identical initial weights for every instance) + fresh optimizer
  1. 'before' committed answer: one sample at T=0.7 with a fixed per-instance seed
  2. for round = 1..R: sample a group of G candidates (CoT prompt, T=0.7) -> rewards ->
       GRPO update (group-normalised advantages, clipped ratio, KL to the frozen base) for E epochs;
       stop early once a candidate gets reward 1 (as in PoT)
  3. 'after' committed answer: one sample with the SAME seed as 'before' (so differences come from
     the policy update, not from sampling noise)
  The adapter is thrown away after each instance.
Rewards:
  game24     : execution feedback from the task checker = fraction of 3 'unit tests' passed
               [parsable expression, uses each input number exactly once, equals 24] (1.0 only if correct)
  crosswords : NO gold. Self-consistency only: 0.5 * agreement of crossing letters between the 5 across
               and 5 down words the model wrote + 0.5 * agreement between those words and its output grid.
Use --no_update for the matched-budget control (same sampling schedule, no policy update)."""
import argparse
import os
import re
import time

from oe_eval.ceng467 import crosswords_core as CW
from oe_eval.ceng467 import game24_core as G24
from oe_eval.ceng467.common import (CallLogger, CallSpec, append_jsonl, load_jsonl, render_chat, save_json,
                                    set_all_seeds, strip_think)

MODELS = {"olmo2-1b": "allenai/OLMo-2-0425-1B-Instruct", "qwen3-1.7b": "Qwen/Qwen3-1.7B",
          "qwen3-4b": "Qwen/Qwen3-4B"}


# ---------------------------------------------------------------------------
# task adapters (reuse OLMES task data / prompts / checker)
# ---------------------------------------------------------------------------
def g24_reward(text, doc):
    s = G24.score_output(text, doc["puzzle"])
    if s["correct"]:
        return 1.0, s
    return (float(not s["extract_fail"]) + float(s["numbers_ok"])) / 3.0, s


def parse_cw_words(text):
    words = {}
    for line in text.split("\n"):
        m = re.match(r"^\s*([hv][1-5])\.\s.*:\s*([A-Za-z]{5})\s*$", line.strip().replace("**", ""))
        if m:
            words[m.group(1).lower()] = m.group(2).upper()
    return words


def cw_reward(text, doc):
    """Gold-free reward: crossing agreement + words/grid agreement."""
    words = parse_cw_words(text)
    board, fail = CW.extract_grid(text)
    cross = 0
    for i in range(5):
        for j in range(5):
            h, v = words.get(f"h{i + 1}"), words.get(f"v{j + 1}")
            cross += int(bool(h and v and h[j] == v[i]))
    agree = 0
    if board is not None:
        ans = CW.get_ans(board)
        for k in range(10):
            name = f"h{k + 1}" if k < 5 else f"v{k - 4}"
            agree += int(words.get(name) == ans[k])
    r = 0.5 * cross / 25 + 0.5 * agree / 10
    return r, {"cross": cross, "agree": agree, "extract_fail": fail}


def cw_gold_score(text, doc):  # evaluation only, never used as reward
    board, _ = CW.extract_grid(text)
    return CW.grid_scores(board, doc["gold"])


TASKS = {
    "game24": {"docs": G24.load_puzzles, "messages": lambda d: G24.cot_messages(d["puzzle"]), "prefix": G24.COT_PREFIX,
               "reward": g24_reward, "kind": "g24_cot", "max_new": 256,
               "gold": lambda t, d: {"correct": float(G24.score_output(t, d["puzzle"])["correct"])}},
    "mini_crosswords": {"docs": CW.load_games, "messages": lambda d: CW.cot_messages(d["clues"]), "prefix": CW.COT_PREFIX,
                        "reward": cw_reward, "kind": "cw_cot", "max_new": 512, "gold": cw_gold_score},
}


# ---------------------------------------------------------------------------
class PoT:
    def __init__(self, args):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.args, self.torch = args, torch
        name = MODELS.get(args.model, args.model)
        self.tok = AutoTokenizer.from_pretrained(name)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            self.dtype = torch.float32
        else:  # T4 has no bf16 -> fp16 (+ GradScaler); A100/L4 -> bf16
            self.dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        base = AutoModelForCausalLM.from_pretrained(name, torch_dtype=self.dtype).to(self.device)
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0, target_modules="all-linear",
                         task_type="CAUSAL_LM")
        torch.manual_seed(args.seed)
        self.model = get_peft_model(base, cfg)  # adapter params are kept in fp32 by PEFT
        self.init_state = {k: v.detach().clone() for k, v in self.model.named_parameters() if v.requires_grad}
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.cost = {}

    # ---- helpers -----------------------------------------------------------
    def reset_adapter(self):
        with self.torch.no_grad():
            for k, p in self.model.named_parameters():
                if k in self.init_state:
                    p.copy_(self.init_state[k])

    def sample(self, prompt_ids, n, seed=None):
        torch = self.torch
        self.model.eval()
        if seed is not None:
            torch.manual_seed(seed)
            if self.device == "cuda":
                torch.cuda.manual_seed_all(seed)
        inp = torch.tensor([prompt_ids], device=self.device)
        with torch.no_grad():
            out = self.model.generate(input_ids=inp, attention_mask=torch.ones_like(inp), do_sample=True,
                                      temperature=0.7, top_p=1.0, max_new_tokens=self.max_new,
                                      num_return_sequences=n, pad_token_id=self.tok.pad_token_id,
                                      stop_strings=["\nInput:"], tokenizer=self.tok, use_cache=True)
        comps = []
        eos_ids = set([self.tok.eos_token_id] + ([self.model.generation_config.eos_token_id]
                                                if isinstance(self.model.generation_config.eos_token_id, int)
                                                else list(self.model.generation_config.eos_token_id or [])))
        for row in out[:, len(prompt_ids):].tolist():
            ids = []
            for t in row:
                if t == self.tok.pad_token_id and t not in eos_ids:
                    break
                ids.append(t)
                if t in eos_ids:
                    break
            comps.append(ids)
        texts = [strip_think(self.tok.decode(c, skip_special_tokens=True)).split("\nInput:")[0] for c in comps]
        return comps, texts

    def seq_logprobs(self, prompt_ids, comp_ids, grad, use_adapter=True):
        torch = self.torch
        ids = torch.tensor([prompt_ids + comp_ids], device=self.device)
        L = len(comp_ids)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            if use_adapter:
                out = self.model(input_ids=ids, logits_to_keep=L + 1, use_cache=False)
            else:
                with self.model.disable_adapter():
                    out = self.model(input_ids=ids, logits_to_keep=L + 1, use_cache=False)
            logits = out.logits[:, :-1].float()
            lp = torch.log_softmax(logits, -1).gather(-1, torch.tensor([comp_ids], device=self.device)[..., None])[..., 0]
        self.cost["fwd_passes"] += 1
        self.cost["train_tokens"] += len(prompt_ids) + L
        return lp[0]

    def grpo_update(self, prompt_ids, comps, rewards, opt, scaler):
        torch, a = self.torch, self.args
        r = torch.tensor(rewards, dtype=torch.float32)
        if r.std() < 1e-6:
            return {"updated": False, "reason": "zero reward variance"}
        adv = ((r - r.mean()) / (r.std() + 1e-4)).tolist()
        keep = [i for i, c in enumerate(comps) if len(c) > 0]
        old = {i: self.seq_logprobs(prompt_ids, comps[i], grad=False).detach() for i in keep}
        ref = {i: self.seq_logprobs(prompt_ids, comps[i], grad=False, use_adapter=False).detach() for i in keep}
        losses = []
        self.model.train()
        for _ in range(a.ppo_epochs):
            opt.zero_grad(set_to_none=True)
            tot = 0.0
            for i in keep:
                lp = self.seq_logprobs(prompt_ids, comps[i], grad=True)
                ratio = torch.exp(lp - old[i])
                s1 = ratio * adv[i]
                s2 = torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * adv[i]
                kl = torch.exp(ref[i] - lp) - (ref[i] - lp) - 1  # k3 estimator
                loss = -(torch.min(s1, s2) - a.beta * kl).mean() / len(keep)
                scaler.scale(loss).backward()
                self.cost["bwd_passes"] += 1
                tot += float(loss)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(self.params, 1.0)
            scaler.step(opt)
            scaler.update()
            self.cost["opt_steps"] += 1
            losses.append(tot)
        self.model.eval()
        return {"updated": True, "losses": losses, "adv": adv}

    # ---- one instance --------------------------------------------------------
    def solve(self, doc, T, logger, inst_seed):
        torch, a = self.torch, self.args
        self.reset_adapter()
        opt = torch.optim.AdamW(self.params, lr=a.lr, weight_decay=0.0)
        scaler = torch.amp.GradScaler(self.device, enabled=(self.dtype == torch.float16))
        self.cost = {"gen_calls": 0, "gen_in_tokens": 0, "gen_out_tokens": 0, "fwd_passes": 0, "bwd_passes": 0,
                     "train_tokens": 0, "opt_steps": 0}
        self.max_new = T["max_new"]
        prompt = render_chat(self.tok, T["messages"](doc), T.get("prefix", ""))
        p_ids = self.tok(prompt, add_special_tokens=False).input_ids
        iid = doc["id"]

        def gen(n, kind, seed=None, rnd=None):
            comps, texts = self.sample(p_ids, n, seed)
            self.cost["gen_calls"] += n
            self.cost["gen_in_tokens"] += n * len(p_ids)
            self.cost["gen_out_tokens"] += sum(len(c) for c in comps)
            logger.log(iid, CallSpec(kind, [], n=n, prompt_vars={"input": doc.get("puzzle") or doc["id"], "round": rnd}),
                       texts, [len(p_ids)] * n, [len(c) for c in comps], cache_hit=False)
            return comps, texts

        _, before = gen(1, "pot_commit_before", seed=inst_seed)
        rounds, solved_any, first_solution = [], False, None
        for rnd in range(1, a.rounds + 1):
            comps, texts = gen(a.group, "pot_sample", rnd=rnd)
            rw = [T["reward"](t, doc) for t in texts]
            rewards = [x[0] for x in rw]
            golds = [T["gold"](t, doc) for t in texts]  # evaluation only
            rec = {"round": rnd, "texts": texts, "rewards": rewards, "gold": golds}
            if max(rewards) >= 1.0 and first_solution is None:
                solved_any = True
                first_solution = texts[rewards.index(max(rewards))]
            if solved_any and a.early_stop:
                rounds.append(rec)
                break
            if not a.no_update:
                rec["update"] = self.grpo_update(p_ids, comps, rewards, opt, scaler)
            rounds.append(rec)
        _, after = gen(1, "pot_commit_after", seed=inst_seed)
        return {"doc_id": iid, "before": before[0], "after": after[0],
                "before_gold": T["gold"](before[0], doc), "after_gold": T["gold"](after[0], doc),
                "before_reward": T["reward"](before[0], doc)[0], "after_reward": T["reward"](after[0], doc)[0],
                "solved_any": solved_any, "first_solution": first_solution, "rounds": rounds,
                "n_rounds": len(rounds), "cost": dict(self.cost)}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen3-1.7b")
    p.add_argument("--bench", default="game24", choices=list(TASKS))
    p.add_argument("--limit", type=int, default=20, help="fixed subset = first N test instances")
    p.add_argument("--seed", type=int, default=1234)
    # PoT paper (App. E.2, Tables 13-14): G=3, LoRA r=8, lr=1e-4, 3 PPO epochs, beta=0.02, clip=0.3, T=0.7
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--ppo_epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--beta", type=float, default=0.02)
    p.add_argument("--clip", type=float, default=0.3)
    p.add_argument("--no_update", action="store_true", help="control: same sampling, no policy update")
    p.add_argument("--no_early_stop", dest="early_stop", action="store_false")
    p.add_argument("--out", default=os.environ.get("CENG467_OUT", "outputs"))
    a = p.parse_args(argv)

    T = TASKS[a.bench]
    name = f"pot_{a.bench}_G{a.group}_R{a.rounds}" + ("_noupdate" if a.no_update else "")
    out_dir = os.path.join(a.out, a.model.strip("/").replace("/", "_"), name)
    os.makedirs(out_dir, exist_ok=True)
    res_path = os.path.join(out_dir, "pot_results.jsonl")
    done = {r["doc_id"]: r for r in load_jsonl(res_path)}
    docs = T["docs"]()[: a.limit]
    set_all_seeds(a.seed)
    pot = PoT(a)
    logger = CallLogger(os.path.join(out_dir, "calls.jsonl"), {"run_id": name, "seed": a.seed})
    t0 = time.time()
    for k, doc in enumerate(docs):
        if doc["id"] in done:
            continue
        t1 = time.time()
        r = pot.solve(doc, T, logger, inst_seed=a.seed * 1000 + k)
        r["elapsed_s"] = time.time() - t1
        append_jsonl(res_path, r)
        done[doc["id"]] = r
        print(f"[{k + 1}/{len(docs)}] {doc['id']} before={r['before_gold']} after={r['after_gold']} "
              f"solved_any={r['solved_any']} rounds={r['n_rounds']} {r['elapsed_s']:.0f}s", flush=True)
    rs = [done[d["id"]] for d in docs]
    n = len(rs)
    key = "correct" if a.bench == "game24" else "word"
    summ = {"bench": a.bench, "model": a.model, "method": name, "seed": a.seed, "n_instances": n,
            "hyperparams": {k: getattr(a, k) for k in ("group", "rounds", "ppo_epochs", "lr", "lora_r", "lora_alpha",
                                                        "beta", "clip", "no_update", "early_stop")},
            "acc_before": sum(r["before_gold"][key] for r in rs) / n,
            "acc_after": sum(r["after_gold"][key] for r in rs) / n,
            "solved_any (checker-selected)": sum(r["solved_any"] for r in rs) / n,
            "elapsed_s_total": sum(r["elapsed_s"] for r in rs)}
    for c in rs[0]["cost"]:
        summ[f"{c}_per_inst"] = sum(r["cost"][c] for r in rs) / n
    summ["gen_tokens_per_inst"] = summ["gen_in_tokens_per_inst"] + summ["gen_out_tokens_per_inst"]
    summ["n_changed_after_update"] = sum(r["before"] != r["after"] for r in rs)
    save_json(os.path.join(out_dir, "summary.json"), summ)
    print(summ, f"session {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

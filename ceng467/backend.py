# CENG467 HW1 - Student: Refia Müleyke Kılıç
"""Runs batches of CallSpecs through the OLMES model backend (VLLM_Verbose.generate_until_verbose).

Design (b) of the homework: a ToT driver that calls the OLMES model backend and writes predictions
in OLMES's output format. Many calls are sent together in one batch (e.g. all states of one search
level across all instances). Identical cacheable states are answered from a cache (logged as hits)."""
import random
import time
from typing import Dict, List, Optional, Tuple

from oe_eval.ceng467.common import CallLogger, CallSpec, gen_kwargs_for, render_chat, stops_for, strip_think
from oe_eval.components.requests import GenerateUntilRequest


class OlmesBackend:
    def __init__(self, model, logger: CallLogger, use_cache: bool = True):
        self.model = model  # an OLMES model object (VLLM_Verbose) or MockModel
        self.tokenizer = model.tokenizer
        self.logger = logger
        self.use_cache = use_cache
        self.cache: Dict[str, Tuple[List[str], List[int], List[int]]] = {}
        self.gen_time = 0.0

    def run(self, batch: List[Tuple[str, CallSpec]]) -> List[List[str]]:
        """batch = [(instance_id, spec)]  ->  list of n outputs per spec (same order)."""
        results: List[Optional[List[str]]] = [None] * len(batch)
        to_run: Dict[str, List[int]] = {}  # spec key -> batch positions needing it
        order: List[str] = []
        for pos, (iid, spec) in enumerate(batch):
            key = spec.key()
            if spec.cacheable and self.use_cache and key in self.cache:
                outs, it, ot = self.cache[key]
                results[pos] = outs
                self.logger.log(iid, spec, outs, it, ot, cache_hit=True)
                continue
            if spec.cacheable and self.use_cache and key in to_run:  # duplicate inside the same batch
                to_run[key].append(pos)
                continue
            if not (spec.cacheable and self.use_cache):
                key = f"{key}#{pos}"
            to_run.setdefault(key, []).append(pos)
            order.append(key)

        requests, owners = [], []
        for key in order:
            pos0 = to_run[key][0]
            spec = batch[pos0][1]
            ctx = render_chat(self.tokenizer, spec.messages, spec.assistant_prefix)
            for _ in range(spec.n):
                requests.append(GenerateUntilRequest(context=ctx, stop_sequences=stops_for(spec.kind),
                                                     generation_kwargs=gen_kwargs_for(spec.kind)))
                owners.append(key)
        if requests:
            t0 = time.time()
            raw = self.model.generate_until_verbose(requests=requests, disable_tqdm=len(requests) < 64)
            self.gen_time += time.time() - t0
        else:
            raw = []
        grouped: Dict[str, List[dict]] = {}
        for key, r in zip(owners, raw):
            grouped.setdefault(key, []).append(r)
        for key in order:
            rs = grouped[key]
            outs = [strip_think(r["continuation"]) for r in rs]
            it = [int(r.get("context_tokens", 0)) for r in rs]
            ot = [int(r.get("num_tokens", 0)) for r in rs]
            positions = to_run[key]
            first = positions[0]
            iid, spec = batch[first]
            self.logger.log(iid, spec, outs, it, ot, cache_hit=False)
            results[first] = outs
            if spec.cacheable and self.use_cache:
                self.cache[spec.key()] = (outs, it, ot)
            for p in positions[1:]:
                results[p] = outs
                self.logger.log(batch[p][0], batch[p][1], outs, it, ot, cache_hit=True)
        return results  # type: ignore


class MockTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
        return "".join(f"<{m['role']}>{m['content']}\n" for m in messages) + "<assistant>"


class MockModel:
    """CPU stand-in used ONLY for local unit tests of the pipeline (never for results)."""

    def __init__(self, seed=0):
        self.tokenizer = MockTokenizer()
        self.rng = random.Random(seed)

    def _out(self, ctx: str) -> str:
        r = self.rng
        last_user = ctx.rsplit("<user>", 1)[-1]
        if "Possible next steps" in last_user:
            nums = last_user.split("Input:")[1].split("\n")[0].split()
            outs = []
            for _ in range(r.randint(0, 5)):
                if len(nums) < 2:
                    break
                a, b = r.sample(range(len(nums)), 2)
                x, y = int(nums[a]), int(nums[b])
                rest = [nums[k] for k in range(len(nums)) if k not in (a, b)]
                outs.append(f"{x} + {y} = {x + y} (left: {' '.join(sorted(rest + [str(x + y)], key=int))})")
            return "\n".join(outs)
        if "Judge:" in last_user:
            return r.choice(["sure", "impossible"])
        if "Steps:" in ctx.split("<assistant>")[-1] and ctx.endswith(")\n"):
            return "Answer: (1 + 2) * 8 = 24"
        if "five letter word" in ctx and "letter" in last_user or ": " in last_user and "_" in last_user:
            return "some reasoning\n" + r.choice(["sure", "maybe", "maybe", "impossible"])
        if "mini crossword" in last_user and "Current Board" in last_user:
            words = ["apple", "about", "lemon", "tempt", "abase", "loner", "rille", "olein", "enter", "agent"]
            return "\n".join(f"{r.choice('hv')}{r.randint(1, 5)}. {r.choice(words)} "
                             f"({r.choice(['certain', 'high', 'medium', 'low'])})" for _ in range(r.randint(1, 6)))
        if "Input:" in last_user and "h1." in last_user:
            rows = ["".join(r.choice("ABCDE") for _ in range(5)) for _ in range(5)]
            return "Thoughts:\nh1. x: AAAAA\n\nOutput:\n" + "\n".join(" ".join(w) for w in rows)
        if "Input:" in last_user:
            return r.choice(["Steps:\n1 + 2 = 3 (left: 3 4 5)\n3 * 4 = 12 (left: 5 12)\n12 * 2 = 24 (left: 24)\n"
                             "Answer: (1 + 2) * 4 * 2 = 24", "Answer: 4 * 5 + 6 - 10 + 4 = 24", "garbage"])
        # value prompt (numbers only)
        return "x + y = z\n" + r.choice(["sure", "likely", "impossible", "likely"])

    def generate_until_verbose(self, requests, disable_tqdm=False):
        res = []
        for q in requests:
            out = self._out(q.context)
            res.append({"continuation": out, "num_tokens": len(out.split()) + 1,
                        "context_tokens": len(q.context.split())})
        return res

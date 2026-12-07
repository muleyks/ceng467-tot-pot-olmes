# CENG467 HW1 - Student: Refia Müleyke Kılıç
"""Shared helpers: chat rendering (thinking OFF), fixed settings, logging, timing."""
import hashlib
import json
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")

# ---------------------------------------------------------------------------
# Fixed settings (Q3). Every model call uses temperature 0.7 (as in the paper).
# ---------------------------------------------------------------------------
TEMPERATURE = 0.7
TOP_P = 1.0
DEFAULT_SEEDS = [1234, 42, 2026]  # 3 seeds for the sampled Part-1 settings

# max new tokens + stop sequences per call type (reported in Q3)
GEN_SETTINGS: Dict[str, Dict[str, Any]] = {
    # Game of 24
    "g24_io": {"max_gen_toks": 64, "stop": ["\nInput:"]},
    "g24_cot": {"max_gen_toks": 384, "stop": ["\nInput:"]},
    "g24_propose": {"max_gen_toks": 256, "stop": ["\nInput:"]},
    "g24_value": {"max_gen_toks": 200, "stop": ["\nInput:"]},
    "g24_final": {"max_gen_toks": 64, "stop": ["\nInput:"]},
    "g24_value_last": {"max_gen_toks": 48, "stop": ["\nInput:"]},
    # Mini crosswords
    "cw_io": {"max_gen_toks": 128, "stop": ["\nInput:"]},
    "cw_cot": {"max_gen_toks": 512, "stop": ["\nInput:"]},
    "cw_propose": {"max_gen_toks": 512, "stop": []},
    "cw_value": {"max_gen_toks": 256, "stop": []},
}


def gen_kwargs_for(kind: str) -> dict:
    s = GEN_SETTINGS[kind]
    return {
        "max_gen_toks": s["max_gen_toks"],
        "do_sample": True,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
    }


def stops_for(kind: str) -> List[str]:
    return list(GEN_SETTINGS[kind]["stop"])


# ---------------------------------------------------------------------------
# Chat rendering. Qwen3 "thinking" is turned OFF by passing enable_thinking=False
# to the HF chat template (the template then inserts an empty <think></think>).
# Templates that do not use the variable (OLMo-2) simply ignore it.
# ---------------------------------------------------------------------------
def render_chat(tokenizer, messages: List[dict], assistant_prefix: str = "") -> str:
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return text + (assistant_prefix or "")


def strip_think(text: str) -> str:
    """Safety net: drop any <think>...</think> block (should be empty with thinking off)."""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.lstrip("\n") if text.startswith("\n") else text


def set_all_seeds(seed: int):
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def short_hash(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]


def save_json(path: str, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path: str):
    with open(path) as f:
        return json.load(f)


def append_jsonl(path: str, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(obj) + "\n")


def load_jsonl(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # half-written last line after a crash
    return out


# ---------------------------------------------------------------------------
# A model call specification (used by baselines, ToT and PoT alike)
# ---------------------------------------------------------------------------
@dataclass
class CallSpec:
    kind: str  # e.g. "g24_value"
    messages: List[dict]
    assistant_prefix: str = ""
    n: int = 1  # number of samples (each sample = one model call)
    prompt_vars: Dict[str, Any] = field(default_factory=dict)  # variable part of the prompt
    cacheable: bool = False  # reuse a stored result for an identical state

    def key(self) -> str:
        return self.kind + "|" + json.dumps(self.messages) + "|" + self.assistant_prefix + f"|n={self.n}"


class CallLogger:
    """Logs EVERY model call (one JSON line per call-spec, with its n outputs)."""

    def __init__(self, path: Optional[str], run_meta: dict):
        self.path = path
        self.meta = run_meta
        self.stats = {"calls": 0, "cache_hits": 0, "in_tokens": 0, "out_tokens": 0}
        self.per_instance: Dict[str, dict] = {}

    def _inst(self, iid):
        return self.per_instance.setdefault(
            str(iid), {"calls": 0, "cache_hits": 0, "in_tokens": 0, "out_tokens": 0}
        )

    def log(self, iid, spec: CallSpec, outputs: List[str], in_toks: List[int], out_toks: List[int],
            cache_hit: bool, extra: Optional[dict] = None):
        rec = {
            "run": self.meta.get("run_id"),
            "seed": self.meta.get("seed"),
            "instance": iid,
            "kind": spec.kind,
            "n": spec.n,
            "prompt_hash": short_hash(spec.key()),
            "prompt_vars": spec.prompt_vars,
            "outputs": outputs,
            "in_tokens": in_toks,
            "out_tokens": out_toks,
            "cache_hit": cache_hit,
            "t": round(time.time(), 2),
        }
        if extra:
            rec.update(extra)
        st = self._inst(iid)
        if cache_hit:
            self.stats["cache_hits"] += 1
            st["cache_hits"] += 1
        else:
            self.stats["calls"] += spec.n
            self.stats["in_tokens"] += sum(in_toks)
            self.stats["out_tokens"] += sum(out_toks)
            st["calls"] += spec.n
            st["in_tokens"] += sum(in_toks)
            st["out_tokens"] += sum(out_toks)
        if self.path:
            append_jsonl(self.path, rec)

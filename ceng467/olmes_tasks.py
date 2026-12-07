# CENG467 HW1 - Student: Refia Müleyke Kılıç
"""OLMES task registration for `game24` and `mini_crosswords`.

Registered task names (see TASK_REGISTRY patch in oe_eval/tasks/oe_eval_tasks/__init__.py):
    game24:io, game24:cot, game24:tot          (game24 == game24:cot)
    mini_crosswords:io, mini_crosswords:cot, mini_crosswords:tot  (mini_crosswords == :cot)
The ':tot' variants are scoring-only: the ToT driver (oe_eval/ceng467/run.py) produces one
final output per instance and scores it with exactly the same metric object.
"""
from typing import List, Union

from oe_eval.ceng467 import crosswords_core as CW
from oe_eval.ceng467 import game24_core as G24
from oe_eval.ceng467.common import gen_kwargs_for, render_chat, stops_for, strip_think
from oe_eval.components.instances import RequestInstance
from oe_eval.components.requests import RequestType
from oe_eval.metrics.metric import Metric
from oe_eval.tasks.base_task import Task


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _resps(group_lst):
    group_lst = sorted(group_lst, key=lambda g: g["idx"])
    return [g["model_resps"] for g in group_lst]


class Game24Metric(Metric):
    """acc_first (sample 0), acc_mean (mean single-sample success = paper's CoT/IO number),
    maj@k (normalized-expression vote), pass@k (oracle, any of first k correct),
    extract_fail_rate, token counts. For ToT results, 'tot_any_correct' (oracle over the b finals)."""

    def __init__(self, ks: List[int], **kwargs):
        super().__init__(**kwargs)
        self.ks = sorted(set(int(k) for k in ks))
        self.metric_names = (["acc_first", "acc_mean"] + [f"maj@{k}" for k in self.ks] +
                             [f"pass@{k}" for k in self.ks])
        self.extra_metric_names = ["extract_fail_rate", "n_extract_fail", "n_no_answer", "n_samples", "out_tokens",
                                   "in_tokens", "tot_any_correct"]
        self.score_aggregation_fns = {"n_extract_fail": {"n_extract_fail": "sum"},
                                      "n_no_answer": {"n_no_answer": "sum"},
                                      "n_samples": {"n_samples": "sum"}}

    def process_one_doc(self, group_lst) -> dict:
        resps = _resps(group_lst)
        doc = group_lst[0]["doc"]
        scored = [G24.score_output(strip_think(r["continuation"]), doc["puzzle"]) for r in resps]
        corr = [s["correct"] for s in scored]
        m = {"acc_first": float(corr[0]), "acc_mean": sum(corr) / len(corr)}
        for k in self.ks:
            sub = scored[:k]
            if len(sub) < k:
                continue
            voted = G24.majority([G24.normalize_for_vote(s["expr"]) if not s["extract_fail"] else None
                                  for s in sub])
            m[f"maj@{k}"] = float(G24.check_expression(voted, doc["puzzle"])["correct"]) if voted else 0.0
            m[f"pass@{k}"] = float(any(s["correct"] for s in sub))
        nf = sum(s["extract_fail"] for s in scored)
        m.update({"extract_fail_rate": nf / len(scored), "n_extract_fail": nf,
                  "n_no_answer": sum(s["no_answer"] for s in scored), "n_samples": len(scored),
                  "out_tokens": sum(r.get("num_tokens", 0) for r in resps),
                  "in_tokens": sum(r.get("context_tokens", 0) for r in resps)})
        if "tot_any_correct" in resps[0]:
            m["tot_any_correct"] = float(resps[0]["tot_any_correct"])
        m["pred_expr"] = scored[0]["expr"]
        return m


class CrosswordMetric(Metric):
    """letter/word/game accuracy of sample 0, mean over samples, and per-cell majority@k."""

    def __init__(self, ks: List[int], **kwargs):
        super().__init__(**kwargs)
        self.ks = sorted(set(int(k) for k in ks))
        names = []
        for lvl in ("letter", "word", "game"):
            names += [f"{lvl}_first", f"{lvl}_mean"] + [f"{lvl}_maj@{k}" for k in self.ks]
        self.metric_names = names
        self.extra_metric_names = ["extract_fail_rate", "n_extract_fail", "n_format_violation", "n_samples",
                                   "out_tokens", "in_tokens", "oracle_letter", "oracle_word", "oracle_game"]
        self.score_aggregation_fns = {"n_extract_fail": {"n_extract_fail": "sum"},
                                      "n_format_violation": {"n_format_violation": "sum"},
                                      "n_samples": {"n_samples": "sum"}}

    def process_one_doc(self, group_lst) -> dict:
        resps = _resps(group_lst)
        doc = group_lst[0]["doc"]
        boards, fails = [], []
        for r in resps:
            b, f = CW.extract_grid(strip_think(r["continuation"]))
            boards.append(b)
            fails.append(f)
        sc = [CW.grid_scores(b, doc["gold"]) for b in boards]
        m = {}
        for lvl in ("letter", "word", "game"):
            m[f"{lvl}_first"] = sc[0][lvl]
            m[f"{lvl}_mean"] = sum(s[lvl] for s in sc) / len(sc)
        for k in self.ks:
            if len(boards) < k:
                continue
            maj = CW.cell_majority(boards[:k])
            ms = CW.grid_scores(maj, doc["gold"])
            for lvl in ("letter", "word", "game"):
                m[f"{lvl}_maj@{k}"] = ms[lvl]
        nf = sum(fails)
        m.update({"extract_fail_rate": nf / len(fails), "n_extract_fail": nf,
                  "n_format_violation": sum(not CW.grid_format_ok(strip_think(r["continuation"])) for r in resps),
                  "n_samples": len(fails),
                  "out_tokens": sum(r.get("num_tokens", 0) for r in resps),
                  "in_tokens": sum(r.get("context_tokens", 0) for r in resps)})
        for lvl in ("letter", "word", "game"):  # "+best state" oracle (ToT only, uses gold)
            if f"oracle_{lvl}" in resps[0]:
                m[f"oracle_{lvl}"] = resps[0][f"oracle_{lvl}"]
        m["pred_board"] = "".join(boards[0]) if boards[0] else None
        return m


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------
class _PuzzleTask(Task):
    VERSION = 0.1
    REQUEST_TYPE = RequestType.GENERATE_UNTIL
    METHOD = "cot"
    KIND_PREFIX = ""

    def download(self, data_dir=None, cache_dir=None, download_mode=None):
        self.dataset = {"test": self._load_docs()}

    def _load_docs(self):
        raise NotImplementedError

    def has_training_docs(self):
        return False

    def has_validation_docs(self):
        return False

    def has_test_docs(self):
        return True

    def test_docs(self):
        return self.dataset["test"]

    def doc_to_target(self, doc):
        return ""

    def messages_for(self, doc):
        raise NotImplementedError

    def construct_requests(self, doc: dict, ctx: Union[str, list, dict], doc_id: int) -> List[RequestInstance]:
        return self.construct_basic_generation_requests(doc=doc, ctx=ctx, doc_id=doc_id, label=doc["id"])

    def build_all_requests(self, limit=None, **kwargs) -> None:
        if limit is None:
            limit = self.task_config.get("limit")
        docs = list(self.test_docs())
        if limit is not None:
            docs = docs[: int(limit)]  # always the FIRST n test instances (no random subsample)
        tok = getattr(self.model, "tokenizer", None) if self.model is not None else None
        instances = []
        for doc_id, doc in enumerate(docs):
            messages, prefix = self.messages_for(doc)
            if tok is not None:
                ctx = render_chat(tok, messages, prefix)  # thinking OFF for Qwen3
            else:
                ctx = {"messages": messages, "assistant_prefix": prefix}
            instances.extend(self.construct_requests(doc, ctx, doc_id))
        self._instances = instances


class Game24Task(_PuzzleTask):
    TASK_CONFIG_DEFAULTS = {
        "native_id_field": "id",
        "primary_metric": "acc_mean",
        "split": "test",
        "use_chat_format": True,
        "random_subsample_seed": None,
        "generation_kwargs": {**gen_kwargs_for("g24_cot"), "stop_sequences": stops_for("g24_cot"),
                              "repeats": 20},
        "metric_kwargs": {"ks": [1, 5, 10, 20]},
        "context_kwargs": {"method": "cot"},
    }

    def _load_docs(self):
        if self.task_config["context_kwargs"].get("dev"):
            return G24.load_dev_puzzles(50)  # prompt development only
        return G24.load_puzzles()

    def doc_to_text(self, doc):
        return doc["puzzle"]

    def messages_for(self, doc):
        method = self.task_config["context_kwargs"].get("method", "cot")
        if method == "io":
            return G24.io_messages(doc["puzzle"]), ""
        return G24.cot_messages(doc["puzzle"]), G24.COT_PREFIX  # cot (and placeholder for tot)

    def make_metrics(self):
        self._metrics = [Game24Metric(ks=self.task_config["metric_kwargs"].get("ks", [1]))]
        return self._metrics


class Game24IO(Game24Task):
    TASK_CONFIG_DEFAULTS = {**Game24Task.TASK_CONFIG_DEFAULTS,
                            "generation_kwargs": {**gen_kwargs_for("g24_io"), "stop_sequences": stops_for("g24_io"),
                                                  "repeats": 20},
                            "context_kwargs": {"method": "io"}}


class Game24ToT(Game24Task):
    TASK_CONFIG_DEFAULTS = {**Game24Task.TASK_CONFIG_DEFAULTS, "primary_metric": "acc_first",
                            "generation_kwargs": {**gen_kwargs_for("g24_cot"),
                                                  "stop_sequences": stops_for("g24_cot"), "repeats": 1},
                            "metric_kwargs": {"ks": [1]}, "context_kwargs": {"method": "tot"}}


class MiniCrosswordsTask(_PuzzleTask):
    TASK_CONFIG_DEFAULTS = {
        "native_id_field": "id",
        "primary_metric": "word_mean",
        "split": "test",
        "use_chat_format": True,
        "random_subsample_seed": None,
        "generation_kwargs": {**gen_kwargs_for("cw_cot"), "stop_sequences": stops_for("cw_cot"), "repeats": 10},
        "metric_kwargs": {"ks": [1, 5, 10]},
        "context_kwargs": {"method": "cot"},
    }

    def _load_docs(self):
        if self.task_config["context_kwargs"].get("dev"):
            return CW.load_dev_games(10)  # prompt development only
        return CW.load_games()

    def doc_to_text(self, doc):
        return CW.render_clues(doc["clues"])

    def messages_for(self, doc):
        method = self.task_config["context_kwargs"].get("method", "cot")
        if method == "io":
            return CW.io_messages(doc["clues"]), ""
        return CW.cot_messages(doc["clues"]), CW.COT_PREFIX

    def make_metrics(self):
        self._metrics = [CrosswordMetric(ks=self.task_config["metric_kwargs"].get("ks", [1]))]
        return self._metrics


class MiniCrosswordsIO(MiniCrosswordsTask):
    TASK_CONFIG_DEFAULTS = {**MiniCrosswordsTask.TASK_CONFIG_DEFAULTS,
                            "generation_kwargs": {**gen_kwargs_for("cw_io"), "stop_sequences": stops_for("cw_io"),
                                                  "repeats": 10},
                            "context_kwargs": {"method": "io"}}


class MiniCrosswordsToT(MiniCrosswordsTask):
    TASK_CONFIG_DEFAULTS = {**MiniCrosswordsTask.TASK_CONFIG_DEFAULTS, "primary_metric": "word_first",
                            "generation_kwargs": {**gen_kwargs_for("cw_cot"), "stop_sequences": stops_for("cw_cot"),
                                                  "repeats": 1},
                            "metric_kwargs": {"ks": [1]}, "context_kwargs": {"method": "tot"}}


CENG467_TASK_REGISTRY = {
    "game24": Game24Task,
    "game24:cot": Game24Task,
    "game24:io": Game24IO,
    "game24:tot": Game24ToT,
    "mini_crosswords": MiniCrosswordsTask,
    "mini_crosswords:cot": MiniCrosswordsTask,
    "mini_crosswords:io": MiniCrosswordsIO,
    "mini_crosswords:tot": MiniCrosswordsToT,
}


# vLLM 0.11 compatibility patch (applied when the task registry is imported)
from oe_eval.ceng467 import vllm_compat as _vc  # noqa: E402

_vc.apply()

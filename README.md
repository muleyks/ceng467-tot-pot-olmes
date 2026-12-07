# Tree of Thoughts & Policy of Thoughts with small open LLMs (in OLMES)

CENG467 (Fall 2026) Homework 1 — **Refia Müleyke Kılıç**

This project reproduces **Tree of Thoughts (ToT)** (Yao et al., 2023) and **Policy of Thoughts (PoT)** (Jiao et al., 2026) with two small open models, inside the [OLMES](https://github.com/allenai/olmes) evaluation framework. It compares them with IO, Chain-of-Thought (CoT) and CoT with Self-Consistency (CoT-SC) prompting on two puzzle benchmarks, at matched compute:
- **Game of 24:** 100 test puzzles.
- **5×5 Mini Crosswords:** 20 test games.

**Models:**
- `allenai/OLMo-2-0425-1B-Instruct`
- `Qwen/Qwen3-1.7B` (thinking mode off)

## Main results

**Game of 24** — success %

| Method | OLMo-2-1B | Qwen3-1.7B | GPT-4 (paper) |
|---|---|---|---|
| IO | 3.2 ± 0.4 | 9.4 ± 0.4 | 7.3 |
| CoT | 0.1 ± 0.0 | 3.1 ± 0.3 | 4.0 |
| CoT-SC (k=20) | 0.0 | 3.7 ± 0.6 | 9.0 (k=100) |
| CoT-SC, ToT-matched budget (k=100) | 0.0 | 3.0 | – |
| ToT b=1 / b=3 / b=5 (top-1) | 0 / 0 / 0 | 1 / 2 / **5** | 45 / – / 62–74 |

**Mini Crosswords** — letter / word / game %

| Method | OLMo-2-1B | Qwen3-1.7B | GPT-4 (paper) |
|---|---|---|---|
| CoT | 8.1 / 0.1 / 0 | 26.9 / 6.6 / 0 | 40.6 / 15.6 / 1 |
| CoT-SC, ToT-matched budget | 12.6 / 0.0 / 0 | 29.4 / 7.5 / 0 | – |
| ToT (DFS + backtracking) | 19.4 / 7.0 / 0 | 28.8 / **11.0** / 0 | 78 / 60 / 20 |
| ToT without backtracking | 9.6 / 2.5 / 0 | 18.6 / 6.0 / 0 | 54.6 / 20 / 5 |

**PoT** (Qwen3-1.7B, Game of 24, first 20 puzzles): 10% of puzzles were solved by some sample. A control run with the same sampling and **no policy update** also solved 10%.

### Key findings
1. **Same trends as the paper, smaller gains.** ToT beats CoT and CoT-SC at the same token budget, and backtracking roughly doubles crossword word accuracy. The gains are much smaller than with GPT-4.
2. **Most CoT failures start at the first step:** ~71% for Qwen3, which agrees with the paper's ~60%.
3. **The self-evaluator is the weak link.** Qwen3 is too pessimistic (it rates many solvable states "impossible"), and OLMo says "sure" to almost everything. With OLMo, ToT therefore gives no gain on Game of 24.
4. **In crosswords the word generator is the bottleneck.** Prunings are mostly correct, but rare gold words are never proposed.
5. **PoT's test-time updates added nothing measurable here.** Rewards are sparse, and the updates learned "use the right numbers" rather than "reach 24".

Full tables are in `results/REPORT/`, plots in `results/FIGURES/`, and logs and error analyses in `results/LOGS/`.

## Repository layout
```
ceng467/                 homework code; goes into olmes/oe_eval/ceng467/
  common.py              chat rendering (thinking off), fixed settings, call logger
  game24_core.py         Game-of-24 data, prompts, answer extractor, exact checker
  crosswords_core.py     crossword data, prompts, board env, extractor, metrics
  olmes_tasks.py         OLMES tasks: game24:{io,cot,tot}, mini_crosswords:{io,cot,tot}
  backend.py             batched calls through the OLMES vLLM backend (+ cache, logging)
  scheduler.py           lock-step batching of many searches
  tot_game24.py          ToT BFS for Game of 24
  tot_crosswords.py      ToT DFS (pruning + backtracking) for crosswords
  pot.py                 Policy of Thoughts (GRPO + LoRA, HF transformers + PEFT)
  run.py                 driver: baselines, ToT, matched CoT-SC, rescoring
  analyze.py             tables, plots, error analysis, DFS traces
  vllm_compat.py         lm_eval 0.4.3 ↔ vLLM 0.11 compatibility patch
  install_hooks.py       registers the tasks in OLMES (2 appended lines)
  data/                  ToT benchmark data (from princeton-nlp/tree-of-thought-llm)
notebooks/               Google Colab notebook that runs everything
results/                 FIGURES/, REPORT/ (tables), LOGS/ (curated logs)
```

## How to run (Google Colab)
1. Clone OLMES at commit `5a51f502d463b8cdc4a2dcad7d7096c41ff1197e`.
2. Copy `ceng467/` into `olmes/oe_eval/ceng467/` and run `python oe_eval/ceng467/install_hooks.py`.
3. Create a **Python 3.12** environment (OLMES does not support 3.13) and run `pip install -e ".[gpu]"`, `pip install peft matplotlib "pyarrow<20" "numpy<2"`.
4. Run the experiments:
   ```bash
   python -m oe_eval.ceng467.run baselines      --model qwen3-1.7b --seed 1234
   python -m oe_eval.ceng467.run tot_game24     --model qwen3-1.7b --b 1 3 5
   python -m oe_eval.ceng467.run tot_crosswords --model qwen3-1.7b [--no_backtrack]
   python -m oe_eval.ceng467.run cotsc_matched  --model qwen3-1.7b --bench game24 --k auto --k_cap 100
   python -m oe_eval.ceng467.pot --model qwen3-1.7b --bench game24 --limit 20 [--no_update]
   python -m oe_eval.ceng467.analyze --out outputs --sub SUBMISSION
   ```
   `notebooks/CENG467_HW1_colab.ipynb` does all of this step by step. On a T4 GPU, add `--dtype float16` to the commands.

**Fixed settings:**
- temperature 0.7 for every call;
- seeds 1234 / 42 / 2026;
- full prompt tokens counted for every call.

**Environment used:** Python 3.12.16, PyTorch 2.8.0, vLLM 0.11.0, transformers 4.57.6, PEFT 0.22.0, on Colab T4/L4 GPUs.

## Credits
- Tasks, prompts and data: [princeton-nlp/tree-of-thought-llm](https://github.com/princeton-nlp/tree-of-thought-llm).
- Evaluation framework: [allenai/olmes](https://github.com/allenai/olmes) (Apache-2.0).
- Papers: Yao et al. 2023 (ToT), Jiao et al. 2026 (PoT), Wang et al. 2023 (Self-Consistency), Shao et al. 2024 (GRPO).
- The code was written with help from an AI assistant (Claude, Anthropic), as disclosed in the homework report.

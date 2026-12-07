# CENG467 HW1 - Student: Refia Müleyke Kılıç
"""Game of 24: data, prompts (from princeton-nlp/tree-of-thought-llm, adapted to chat),
deterministic answer extractor, exact-rational checker, vote normalizer.

The checker / solver are used ONLY to score final answers (and for post-hoc error
analysis); they are never used inside the search."""
import ast
import csv
import itertools
import os
import re
from collections import Counter
from fractions import Fraction
from typing import List, Optional, Tuple

from oe_eval.ceng467.common import DATA_DIR

# ---------------------------------------------------------------------------
# Data: rows 900-999 (0-based) of data/24/24.csv  == Rank 901-1000 (paper test split)
# ---------------------------------------------------------------------------
TEST_START, TEST_END = 900, 1000


def load_puzzles(start: int = TEST_START, end: int = TEST_END) -> List[dict]:
    with open(os.path.join(DATA_DIR, "24.csv")) as f:
        rows = list(csv.DictReader(f))
    docs = []
    for i in range(start, end):
        r = rows[i]
        docs.append({"id": f"g24_{i}", "row": i, "rank": int(r["Rank"]), "puzzle": r["Puzzles"].strip()})
    return docs


def load_dev_puzzles(n: int = 20) -> List[dict]:
    """Prompt-development instances (NOT the test set): ranks 1..900, every 45th."""
    return [d for d in load_puzzles(0, 900)][::45][:n]


# ---------------------------------------------------------------------------
# Prompts (official few-shot content, split into chat turns)
# ---------------------------------------------------------------------------
IO_INSTR = "Use numbers and basic arithmetic operations (+ - * /) to obtain 24."
COT_INSTR = ("Use numbers and basic arithmetic operations (+ - * /) to obtain 24. Each step, you are only "
             "allowed to choose two of the remaining numbers to obtain a new number.")

IO_SHOTS = [
    ("4 4 6 8", "(4 + 8) * (6 - 4) = 24"),
    ("2 9 10 12", "2 * 12 * (10 - 9) = 24"),
    ("4 9 10 13", "(13 - 9) * (10 - 4) = 24"),
    ("1 4 8 8", "(8 / 4 + 1) * 8 = 24"),
    ("5 5 5 9", "5 + 5 + 5 + 9 = 24"),
]

COT_SHOTS = [
    ("4 4 6 8", ["4 + 8 = 12 (left: 4 6 12)", "6 - 4 = 2 (left: 2 12)", "2 * 12 = 24 (left: 24)"],
     "(6 - 4) * (4 + 8) = 24"),
    ("2 9 10 12", ["12 * 2 = 24 (left: 9 10 24)", "10 - 9 = 1 (left: 1 24)", "24 * 1 = 24 (left: 24)"],
     "(12 * 2) * (10 - 9) = 24"),
    ("4 9 10 13", ["13 - 10 = 3 (left: 3 4 9)", "9 - 3 = 6 (left: 4 6)", "4 * 6 = 24 (left: 24)"],
     "4 * (9 - (13 - 10)) = 24"),
    ("1 4 8 8", ["8 / 4 = 2 (left: 1 2 8)", "1 + 2 = 3 (left: 3 8)", "3 * 8 = 24 (left: 24)"],
     "(1 + 8 / 4) * 8 = 24"),
    ("5 5 5 9", ["5 + 5 = 10 (left: 5 9 10)", "10 + 5 = 15 (left: 9 15)", "15 + 9 = 24 (left: 24)"],
     "((5 + 5) + 5) + 9 = 24"),
]

PROPOSE_INSTR = ("Choose two of the given numbers and combine them with one basic arithmetic operation "
                 "(+ - * /). List possible next steps, one per line, exactly in the format of the example.")
PROPOSE_SHOT = ("2 8 8 14", [
    "2 + 8 = 10 (left: 8 10 14)", "8 / 2 = 4 (left: 4 8 14)", "14 + 2 = 16 (left: 8 8 16)",
    "2 * 8 = 16 (left: 8 14 16)", "8 - 2 = 6 (left: 6 8 14)", "14 - 8 = 6 (left: 2 6 8)",
    "14 /  2 = 7 (left: 7 8 8)", "14 - 2 = 12 (left: 8 8 12)"])

VALUE_INSTR = "Evaluate if given numbers can reach 24 (sure/likely/impossible)"
VALUE_SHOTS = [
    ("10 14", "10 + 14 = 24\nsure"),
    ("11 12", "11 + 12 = 23\n12 - 11 = 1\n11 * 12 = 132\n11 / 12 = 0.91\nimpossible"),
    ("4 4 10", "4 + 4 + 10 = 8 + 10 = 18\n4 * 10 - 4 = 40 - 4 = 36\n(10 - 4) * 4 = 6 * 4 = 24\nsure"),
    ("4 9 11", "9 + 11 + 4 = 20 + 4 = 24\nsure"),
    ("5 7 8", "5 + 7 + 8 = 12 + 8 = 20\n(8 - 5) * 7 = 3 * 7 = 21\nI cannot obtain 24 now, but numbers are "
              "within a reasonable range\nlikely"),
    ("5 6 6", "5 + 6 + 6 = 17\n(6 - 5) * 6 = 1 * 6 = 6\nI cannot obtain 24 now, but numbers are within a "
              "reasonable range\nlikely"),
    ("10 10 11", "10 + 10 + 11 = 31\n(11 - 10) * 10 = 10\n10 10 10 are all too big\nimpossible"),
    ("1 3 3", "1 * 3 * 3 = 9\n(1 + 3) * 3 = 12\n1 3 3 are all too small\nimpossible"),
]

VALUE_LAST_INSTR = ("Use numbers and basic arithmetic operations (+ - * /) to obtain 24. Given an input and an "
                    "answer, give a judgement (sure/impossible) if the answer is correct, i.e. it uses each "
                    "input exactly once and no other numbers, and reach 24.")
VALUE_LAST_SHOTS = [
    ("4 4 6 8", "(4 + 8) * (6 - 4) = 24", "sure"),
    ("2 9 10 12", "2 * 12 * (10 - 9) = 24", "sure"),
    ("4 9 10 13", "(13 - 9) * (10 - 4) = 24", "sure"),
    ("4 4 6 8", "(4 + 8) * (6 - 4) + 1 = 25", "impossible"),
    ("2 9 10 12", "2 * (12 - 10) = 24", "impossible"),
    ("4 9 10 13", "(13 - 4) * (10 - 9) = 24", "impossible"),
]

VALUE_MAP = {"sure": 20.0, "likely": 1.0, "impossible": 0.001}


def _multiturn(instr: str, shots: List[Tuple[str, str]], final_user: str) -> List[dict]:
    msgs = []
    for i, (u, a) in enumerate(shots):
        msgs.append({"role": "user", "content": (instr + "\n\n" + u) if i == 0 else u})
        msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": final_user})
    return msgs


def io_messages(puzzle: str) -> List[dict]:
    shots = [(f"Input: {x}", f"Answer: {a}") for x, a in IO_SHOTS]
    return _multiturn(IO_INSTR, shots, f"Input: {puzzle}")


COT_REMINDER = ("(Plain text only, no markdown or LaTeX: write exactly three steps 'a op b = c (left: ...)', "
                "then one line 'Answer: <expression> = 24'.)")


def cot_messages(puzzle: str) -> List[dict]:
    shots = [(f"Input: {x}", "Steps:\n" + "\n".join(st) + f"\nAnswer: {a}") for x, st, a in COT_SHOTS]
    return _multiturn(COT_INSTR, shots, f"Input: {puzzle}\n{COT_REMINDER}")


COT_PREFIX = "Steps:\n"  # assistant prefix: keeps chat models in the few-shot format (prompt development on dev set)
IO_PREFIX = "Answer:"


def final_step_messages(puzzle: str, steps: str) -> Tuple[List[dict], str]:
    """ToT last step: CoT prompt + the 3 steps so far as assistant prefix; model writes 'Answer: ...'."""
    return cot_messages(puzzle), "Steps:\n" + steps


def propose_messages(numbers: str) -> List[dict]:
    x, lines = PROPOSE_SHOT
    shots = [(f"Input: {x}\nPossible next steps:", "\n".join(lines))]
    return _multiturn(PROPOSE_INSTR, shots, f"Input: {numbers}\nPossible next steps:")


VALUE_REMINDER = ("(Answer briefly in plain text like the examples: at most three short lines of arithmetic, no "
                  "markdown or LaTeX. The last line must be exactly one word: sure, likely or impossible.)")


def value_messages(numbers: str) -> List[dict]:
    return _multiturn(VALUE_INSTR, VALUE_SHOTS, f"{numbers}\n{VALUE_REMINDER}")


def value_last_messages(puzzle: str, answer: str) -> List[dict]:
    shots = [(f"Input: {x}\nAnswer: {a}\nJudge:", j) for x, a, j in VALUE_LAST_SHOTS]
    return _multiturn(VALUE_LAST_INSTR, shots, f"Input: {puzzle}\nAnswer: {answer}\nJudge:")


# ---------------------------------------------------------------------------
# Parsing model outputs (format parsing only - no arithmetic checking)
# ---------------------------------------------------------------------------
STEP_RE = re.compile(r"^(.+?=\s*[^()=]+?)\s*\(left:\s*([^)]*)\)\s*\.?$", re.I)
BULLET_RE = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+")


def parse_proposals(text: str) -> List[Tuple[str, str]]:
    """Return [(normalized_step_line, left_numbers_string)] in the order written by the model."""
    out, seen = [], set()
    for raw in text.split("\n"):
        line = BULLET_RE.sub("", raw.strip().replace("**", "").replace("`", "")).strip()
        m = STEP_RE.match(line)
        if not m:
            continue
        expr, left = m.group(1).strip(), " ".join(m.group(2).replace(",", " ").split())
        if not left:
            continue
        step = f"{expr} (left: {left})"
        if step in seen:
            continue
        seen.add(step)
        out.append((step, left))
    return out


def parse_value(text: str) -> Optional[str]:
    """Verdict = keyword on the last non-empty line (as in the official code); fallback: last keyword."""
    lines = [l.strip().lower() for l in text.strip().split("\n") if l.strip()]
    if not lines:
        return None
    last = lines[-1].strip(" .*`:")
    for k in ("impossible", "likely", "sure"):
        if last == k or last.endswith(k) or last.startswith(k):
            return k
    found = re.findall(r"\b(sure|likely|impossible)\b", text.lower())
    return found[-1] if found else None


def value_from_outputs(outputs: List[str]) -> Tuple[float, List[Optional[str]]]:
    verdicts = [parse_value(o) for o in outputs]
    return sum(VALUE_MAP.get(v, 0.0) for v in verdicts if v), verdicts


# ---------------------------------------------------------------------------
# Deterministic answer extractor + exact rational checker
# ---------------------------------------------------------------------------
_LATEX = [("\\times", "*"), ("\\cdot", "*"), ("\\div", "/"), ("\\left", ""), ("\\right", ""),
          ("×", "*"), ("÷", "/"), ("−", "-"), ("–", "-"), ("\\(", ""), ("\\)", ""), ("\\[", ""), ("\\]", ""),
          ("{", "("), ("}", ")")]


def _clean_expr(expr: str) -> str:
    for a, b in _LATEX:
        expr = expr.replace(a, b)
    expr = re.sub(r"\\frac\s*\(([^()]*)\)\s*\(([^()]*)\)", r"((\1)/(\2))", expr)
    expr = re.split(r"[=\u2248\u2260]", expr)[0]  # left side of '=', also '≈' / '≠'
    expr = expr.strip().strip("\"'\u201c\u201d\u2018\u2019").strip()  # stray quotes around the answer
    while expr.endswith(")") and expr.count(")") > expr.count("("):  # unbalanced trailing ')'
        expr = expr[:-1].strip()
    return expr.strip(".").strip()


def extract_expression(text: str) -> Optional[str]:
    """Expression from the LAST 'Answer:' marker (left side of '='). If the marker line is empty (markdown
    heading such as '### Answer:'), the next non-empty line is used. Markdown / LaTeX wrappers are removed."""
    text = text.replace("**", "").replace("`", "").replace("$", "")
    lines = text.split("\n")
    idx = [i for i, l in enumerate(lines) if "answer:" in l.lower()]
    if not idx:
        # fallback (deterministic): the model's LAST equation that ends in '= 24' and is not a step '(left: ...)'
        eq = [l for l in lines if "left:" not in l.lower() and re.search(r"(=|\u2248)\s*24\s*\.?\s*$", l.strip())]
        if not eq:
            return None
        line = re.sub(r"^\s*(?:[-*\u2022#]+|\d+[.)])\s*", "", eq[-1])
        line = re.sub(r"^[A-Za-z][A-Za-z ]*:\s*", "", line)  # drop a leading label such as 'Final:'
        expr = _clean_expr(line)
        return expr or None
    i = idx[-1]
    line = lines[i]
    expr = line[line.lower().rindex("answer:") + len("answer:"):]
    if not expr.strip():
        nxt = [l for l in lines[i + 1:] if l.strip() and not set(l.strip()) <= set("-=#*_ ")]
        if not nxt:
            return None
        expr = nxt[0]
    expr = _clean_expr(expr)
    return expr or None


_ALLOWED_OPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
                ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b}


def _eval_node(node, nums: List[int]) -> Fraction:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, nums)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        a, b = _eval_node(node.left, nums), _eval_node(node.right, nums)
        return _ALLOWED_OPS[type(node.op)](a, b)  # ZeroDivisionError propagates
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):  # '-33' is a (wrong) answer
        v = _eval_node(node.operand, nums)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        nums.append(node.value)
        return Fraction(node.value)
    if isinstance(node, ast.Constant) and isinstance(node.value, float):  # e.g. '15.625': a (wrong) answer
        nums.append(node.value)
        return Fraction(str(node.value))
    raise ValueError(f"disallowed syntax: {ast.dump(node)[:60]}")


def parse_expression(expr: str):
    """Returns (ast_tree, used_numbers) or raises ValueError (unparsable)."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise ValueError(str(e))
    return tree


def check_expression(expr: Optional[str], puzzle: str) -> dict:
    """{'extracted', 'parsable', 'numbers_ok', 'value', 'correct'} with exact Fraction arithmetic."""
    res = {"extracted": expr is not None, "parsable": False, "numbers_ok": False, "value": None, "correct": False}
    if expr is None:
        return res
    try:
        tree = parse_expression(expr)
        nums: List[int] = []
        val = _eval_node(tree, nums)
        res["parsable"] = True
    except ZeroDivisionError:
        res["parsable"] = True
        res["value"] = "div0"
        nums = [n.value for n in ast.walk(ast.parse(expr, mode="eval")) if isinstance(n, ast.Constant)]
        res["numbers_ok"] = Counter(nums) == Counter(int(x) for x in puzzle.split())
        return res
    except (ValueError, TypeError, RecursionError):
        return res
    res["numbers_ok"] = Counter(nums) == Counter(int(x) for x in puzzle.split())
    res["value"] = str(val)
    res["correct"] = bool(res["numbers_ok"] and val == 24)
    return res


def score_output(text: str, puzzle: str) -> dict:
    expr = extract_expression(text)
    r = check_expression(expr, puzzle)
    r["expr"] = expr
    # "extraction failure" = no Answer line OR not a parsable +-*/ expression
    r["extract_fail"] = not (r["extracted"] and r["parsable"])
    r["no_answer"] = expr is None  # model never wrote an 'Answer:' line (e.g. hit the token limit)
    return r


def normalize_for_vote(expr: Optional[str]) -> Optional[str]:
    """Parsed (AST) form: ast.unparse removes spaces and redundant brackets."""
    if expr is None:
        return None
    try:
        return ast.unparse(ast.parse(expr, mode="eval"))
    except Exception:
        return re.sub(r"\s+", "", expr)


def majority(items: List[Optional[str]]) -> Optional[str]:
    """Most frequent non-None item; ties broken by first appearance (deterministic)."""
    valid = [x for x in items if x is not None]
    if not valid:
        return None
    c = Counter(valid)
    best = max(c.values())
    for x in valid:
        if c[x] == best:
            return x
    return None


# ---------------------------------------------------------------------------
# Post-hoc analysis helpers (NOT used inside the search)
# ---------------------------------------------------------------------------
def solvable(numbers: List[Fraction], target=Fraction(24)) -> bool:
    nums = [Fraction(x) for x in numbers]
    if len(nums) == 1:
        return nums[0] == target
    for i, j in itertools.permutations(range(len(nums)), 2):
        rest = [nums[k] for k in range(len(nums)) if k not in (i, j)]
        a, b = nums[i], nums[j]
        cands = [a + b, a - b, a * b]
        if b != 0:
            cands.append(a / b)
        for c in cands:
            if solvable(rest + [c], target):
                return True
    return False


def parse_numbers(s: str) -> Optional[List[Fraction]]:
    try:
        return [Fraction(x) for x in s.replace(",", " ").split()]
    except (ValueError, ZeroDivisionError):
        return None

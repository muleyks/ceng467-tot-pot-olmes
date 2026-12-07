# CENG467 HW1 - Student: Refia Müleyke Kılıç
"""5x5 Mini Crosswords: data, prompts (from the official ToT repo, adapted to chat),
board environment (ported from MiniCrosswordsEnv), extractor and letter/word/game metrics."""
import json
import os
import re
from collections import Counter
from typing import List, Optional, Tuple

from oe_eval.ceng467.common import DATA_DIR

# ---------------------------------------------------------------------------
# Data: the 20 test games of mini0505_0_100_5.json (= games 0,5,...,95 of mini0505.json)
# ---------------------------------------------------------------------------


def load_games() -> List[dict]:
    with open(os.path.join(DATA_DIR, "mini0505_0_100_5.json")) as f:
        data = json.load(f)
    docs = []
    for k, (clues, gold) in enumerate(data):
        docs.append({"id": f"cw_{5 * k}", "game": 5 * k, "clues": clues, "gold": [c.upper() for c in gold]})
    return docs


def load_dev_games(n: int = 10) -> List[dict]:
    """Prompt-development games (NOT test): games 1,6,11,... of mini0505.json."""
    with open(os.path.join(DATA_DIR, "mini0505.json")) as f:
        data = json.load(f)
    idx = [i for i in range(len(data)) if i % 5 == 1][:n]
    return [{"id": f"cwdev_{i}", "game": i, "clues": data[i][0], "gold": [c.upper() for c in data[i][1]]}
            for i in idx]


def render_clues(clues: List[str]) -> str:
    s = ""
    for i in range(5):
        s += f"h{i + 1}. {clues[i]}\n"
    for i in range(5):
        s += f"v{i + 1}. {clues[5 + i]}\n"
    return s


# ---------------------------------------------------------------------------
# Few-shot examples (official standard / cot prompts)
# ---------------------------------------------------------------------------
SHOTS = [
    (["A lunar valley", "A fatty oil", "To entice", "To lower; to reduce", "A solitary person",
      "According to the roster", "Another name for Port-Francqui", "An illicit lover; a European lake",
      "To lisp", "To come in"],
     ["RILLE", "OLEIN", "TEMPT", "ABASE", "LONER"],
     ["ROTAL", "ILEBO", "LEMAN", "LIPSE", "ENTER"]),
    (["One who saws", "A fungus genus", "An assessor", "Pasture land", "Receiving by the ear",
      "To swell; to increase", "The Brazilian macaw; an Australian bird", "A Timorese island",
      "Excessive fluid accumulation", "Dewy; roscid"],
     ["SAWER", "UREDO", "RATER", "GRAMA", "EARAL"],
     ["SURGE", "ARARA", "WETAR", "EDEMA", "RORAL"]),
    (["Dandruff; scum; the bull-trout", "One who greets; to vacillate; a British river",
      "A Turkish written decree", "Mignon; petty; little",
      "A bishop's permission for a priest to leave a diocese",
      "To steal; to brush across", "A sedge (a primitive three-sided grass)", "Grape jam",
      "A flatworm larva", "Ore refuse; to prepare material for glass by heat"],
     ["SCURF", "WAVER", "IRADE", "PETIT", "EXEAT"],
     ["SWIPE", "CAREX", "UVATE", "REDIA", "FRETT"]),
    (["Presented; revealed", "An interjection expressing sorrow", "Benefit; result", "A cigarette",
      "Chased up a tree", "Swarthy; tawny", "An apiarist or bee keeper", "To speak formally",
      "To indite; to scribble", "An insecticide"],
     ["SHOWN", "WIRRA", "AVAIL", "RETTE", "TREED"],
     ["SWART", "HIVER", "ORATE", "WRITE", "NALED"]),
    (["Scald; an ancient Scandinavian bard", "H2O; to irrigate",
      "The companion to an \"intro\", a postscript or exit piece", "An artificial fabric",
      "Deep religious feeling", "To rush; to stoop; a descent", "A New Zealand fir tree", "Mine refuse",
      "The garden dormouse", "Like a drone; humming"],
     ["SKALD", "WATER", "OUTRO", "ORLON", "PIETY"],
     ["SWOOP", "KAURI", "ATTLE", "LEROT", "DRONY"]),
]

IO_INSTR = ("Solve 5x5 mini crosswords. Given an input of 5 horizontal clues and 5 vertical clues, generate an "
            "output of 5 rows, where each row is 5 letter separated by space.")
COT_INSTR = ("Solve 5x5 mini crosswords. Given an input of 5 horizontal clues and 5 vertical clues, generate "
             "thoughts about which 5-letter word fits each clue, then an output of 5 rows, where each row is 5 "
             "letter separated by space.")


def _grid_text(rows: List[str]) -> str:
    return "\n".join(" ".join(r) for r in rows)


def _multiturn(instr, shots, final_user):
    msgs = []
    for i, (u, a) in enumerate(shots):
        msgs.append({"role": "user", "content": (instr + "\n\n" + u) if i == 0 else u})
        msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": final_user})
    return msgs


def io_messages(clues: List[str]) -> List[dict]:
    shots = [("Input:\n" + render_clues(c).strip(), "Output:\n" + _grid_text(h)) for c, h, v in SHOTS]
    return _multiturn(IO_INSTR, shots, "Input:\n" + render_clues(clues).strip())


def cot_messages(clues: List[str]) -> List[dict]:
    shots = []
    for c, h, v in SHOTS:
        words = h + v
        th = "\n".join(f"{line.split('. ', 1)[0]}. {c[i]}: {words[i]}"
                       for i, line in enumerate(render_clues(c).strip().split("\n")))
        shots.append(("Input:\n" + render_clues(c).strip(), "Thoughts:\n" + th + "\n\nOutput:\n" + _grid_text(h)))
    return _multiturn(COT_INSTR, shots, "Input:\n" + render_clues(clues).strip())


PROPOSE_TMPL = '''Let's play a 5 x 5 mini crossword, where each word should have exactly 5 letters.

{input}

Given the current status, list all possible answers for unfilled or changed words, and your confidence levels (certain/high/medium/low), using the format "h1. apple (medium)". Use "certain" cautiously and only when you are 100% sure this is the correct word. You can list more then one possible answer for each word.'''

VALUE_INSTR = ("Evaluate if there exists a five letter word of some meaning that fit some letter constraints "
               "(sure/maybe/impossible).")
VALUE_SHOTS = [
    ("Incorrect; to injure: w _ o _ g",
     "The letter constraint is: 5 letters, letter 1 is w, letter 3 is o, letter 5 is g.\nSome possible words that "
     "mean \"Incorrect; to injure\":\nwrong (w r o n g): 5 letters, letter 1 is w, letter 3 is o, letter 5 is g. "
     "fit!\nsure"),
    ("A person with an all-consuming enthusiasm, such as for computers or anime: _ _ _ _ u",
     "The letter constraint is: 5 letters, letter 5 is u.\nSome possible words that mean \"A person with an "
     "all-consuming enthusiasm, such as for computers or anime\":\ngeek (g e e k): 4 letters, not 5\notaku "
     "(o t a k u): 5 letters, letter 5 is u\nsure"),
    ("Dewy; roscid: r _ _ _ l",
     "The letter constraint is: 5 letters, letter 1 is r, letter 5 is l.\nSome possible words that mean \"Dewy; "
     "roscid\":\nmoist (m o i s t): 5 letters, letter 1 is m, not r\nhumid (h u m i d): 5 letters, letter 1 is h, "
     "not r\nI cannot think of any words now. Only 2 letters are constrained, it is still likely\nmaybe"),
    ("A woodland: _ l _ d e",
     "The letter constraint is: 5 letters, letter 2 is l, letter 4 is d, letter 5 is e.\nSome possible words that "
     "mean \"A woodland\":\nforest (f o r e s t): 6 letters, not 5\nwoods (w o o d s): 5 letters, letter 2 is o, "
     "not l\ngrove (g r o v e): 5 letters, letter 2 is r, not l\nI cannot think of any words now. 3 letters are "
     "constrained, and _ l _ d e seems a common pattern\nmaybe"),
    ("An inn: _ d _ w f",
     "The letter constraint is: 5 letters, letter 2 is d, letter 4 is w, letter 5 is f.\nSome possible words that "
     "mean \"An inn\":\nhotel (h o t e l): 5 letters, letter 2 is o, not d\nlodge (l o d g e): 5 letters, letter 2 "
     "is o, not d\nI cannot think of any words now. 3 letters are constrained, and it is extremely unlikely to "
     "have a word with pattern _ d _ w f to mean \"An inn\"\nimpossible"),
    ("Chance; a parasitic worm; a fish: w r a k _",
     "The letter constraint is: 5 letters, letter 1 is w, letter 2 is r, letter 3 is a, letter 4 is k.\nSome "
     "possible words that mean \"Chance; a parasitic worm; a fish\":\nfluke (f l u k e): 5 letters, letter 1 is f, "
     "not w\nI cannot think of any words now. 4 letters are constrained, and it is extremely unlikely to have a "
     "word with pattern w r a k _ to mean \"Chance; a parasitic worm; a fish\"\nimpossible"),
]


PROPOSE_REMINDER = ('\n\nAnswer ONLY with lines of the form "h1. apple (medium)": one 5-letter candidate per line, '
                    'no explanations, no markdown.')
VALUE_REMINDER = ("(Answer briefly in plain text like the examples, no markdown. The last line must be exactly one "
                  "word: sure, maybe or impossible.)")


def propose_messages(obs: str) -> List[dict]:
    return [{"role": "user", "content": PROPOSE_TMPL.format(input=obs) + PROPOSE_REMINDER}]


def value_messages(line: str) -> List[dict]:
    return _multiturn(VALUE_INSTR, VALUE_SHOTS, f"{line}\n{VALUE_REMINDER}")


# ---------------------------------------------------------------------------
# Board environment (functional port of the official MiniCrosswordsEnv)
# ---------------------------------------------------------------------------
def get_ans(board: List[str]) -> List[str]:
    return ["".join(board[i * 5:(i + 1) * 5]) for i in range(5)] + ["".join(board[i::5]) for i in range(5)]


def render_obs(clues, board, status) -> str:
    ans = get_ans(board)

    def ans_block(st):
        s = ""
        for i in range(10):
            if status[i] == st:
                name = f"h{i + 1}" if i < 5 else f"v{i - 4}"
                s += f"{name}. {clues[i]}: {ans[i]}\n"
        return s

    b = "Current Board:\n" + "".join("".join(board[i * 5:(i + 1) * 5]) + "\n" for i in range(5))
    return b + "\nUnfilled:\n" + ans_block(0) + "\nFilled:\n" + ans_block(1) + "\nChanged:\n" + ans_block(2)


def step(board: List[str], status: List[int], action: str) -> Tuple[List[str], List[int], bool]:
    """Apply 'h2. apple'. Returns (new_board, new_status, valid). status: 0 unfilled, 1 filled, 2 changed."""
    action = action.strip().split("\n")[-1]
    parts = action.split(". ")
    if len(parts) != 2 or len(parts[1]) != 5 or parts[0][:1] not in ("h", "v"):
        return board, status, False
    pos, word = parts
    try:
        idx = int(pos[1:]) - 1
    except ValueError:
        return board, status, False
    if not 0 <= idx < 5:
        return board, status, False
    nb = list(board)
    if pos.startswith("h"):
        nb[idx * 5:(idx + 1) * 5] = list(word.upper())
    else:
        nb[idx::5] = list(word.upper())
        idx += 5
    old, new = get_ans(board), get_ans(nb)
    ns = [2 if any(l != nl and l != "_" for l, nl in zip(o, n_)) else s for s, o, n_ in zip(status, old, new)]
    ns[idx] = 1
    return nb, ns, True


def n_filled_words(board) -> int:
    return sum("_" not in a for a in get_ans(board))


def value_line(clue: str, ans: str) -> str:
    return f"{clue}: {' '.join(ans.lower())}"


CONF = {"certain": 1.0, "high": 0.5, "medium": 0.2, "low": 0.1}
PROP_RE = re.compile(r"^([hv][1-5])\.\s*([a-zA-Z]{5})\s*\((certain|high|medium|low)\).*$", re.I)


CAND_RE = re.compile(r"\b([a-zA-Z]{5})\b\s*\((certain|high|medium|low)\)", re.I)
CLUE_RE = re.compile(r"(?<![a-zA-Z])([hv][1-5])\.", re.I)


def parse_proposals(text: str) -> List[Tuple[str, float]]:
    """Format parsing only. Accepts the official 'h1. apple (medium)' lines and, leniently, chat-style output where
    a clue header ('### h1. ...') is followed by candidates such as '- task (certain)'. Only 5-letter words count
    (as in the official regex)."""
    out, cur = [], None
    for raw in text.split("\n"):
        line = raw.replace("**", "").replace("`", "").replace("*", " ").strip()
        line = re.sub(r"^\s*(?:[-\u2022#]+|\d+[.)])\s*", "", line)
        m = PROP_RE.match(line)
        if m:
            out.append((m.group(1).lower() + ". " + m.group(2).lower(), CONF[m.group(3).lower()]))
            cur = m.group(1).lower()
            continue
        c = CLUE_RE.search(line)
        if c and c.start() < 4:
            cur = c.group(1).lower()
        if cur is None:
            continue
        for w, conf in CAND_RE.findall(line):
            out.append((cur + ". " + w.lower(), CONF[conf.lower()]))
    return out


def parse_value(text: str) -> Optional[str]:
    lines = [l.strip().lower().strip(" .*`:") for l in text.strip().split("\n") if l.strip()]
    if lines:
        for k in ("impossible", "maybe", "sure"):
            if lines[-1] == k or lines[-1].endswith(k) or lines[-1].startswith(k):
                return k
    found = re.findall(r"\b(sure|maybe|impossible)\b", text.lower())
    return found[-1] if found else None


# ---------------------------------------------------------------------------
# Extractor + metrics
# ---------------------------------------------------------------------------
ROW_SPACED = re.compile(r"^\s*([A-Za-z_](?:\s+[A-Za-z_]){1,11})\s*$")  # 2..12 single letters separated by spaces
ROW_TIGHT = re.compile(r"^\s*([A-Za-z_]{2,12})\s*$")
COT_PREFIX = "Thoughts:\n"  # assistant prefix keeping chat models in the few-shot format


def _fit5(row: str) -> str:
    """A row with the wrong length is a WRONG answer, not an extraction failure: pad with '_' / cut to 5."""
    return (row + "_____")[:5]


LOOSE_ROW = re.compile(r"^[A-Za-z_][A-Za-z_\s;,.\-']*$")


def extract_grid(text: str) -> Tuple[Optional[List[str]], bool]:
    """Returns (25 letters or None, extraction_failed). Deterministic rules, applied after the last 'Output:':
      1. rows of single letters separated by spaces ('R I L L E') or 5-letter words ('RILLE');
      2. inside the 'Output:' block, any line made only of letters/spaces/punctuation counts as a row: its letters are read left to
         right and the row is cut / padded to 5 ('DUTY PILE' -> 'DUTYP'). Such malformed rows are WRONG answers,
         not extraction failures; they are counted separately (grid_format_ok).
    The last 5 rows are used; missing rows are blank. Extraction fails only if no row at all is found."""
    text = text.replace("**", "").replace("`", "").replace("|", " ")
    has_marker = "output:" in text.lower()
    if has_marker:
        text = text[text.lower().rindex("output:") + len("output:"):]
    rows = []
    for line in text.split("\n"):
        line = line.strip()
        if not line or line.lower().rstrip(":") in ("output", "thoughts", "input"):
            continue
        m = ROW_SPACED.match(line)
        if m:
            rows.append(_fit5("".join(m.group(1).split()).upper()))
            continue
        m = ROW_TIGHT.match(line)
        if m:
            rows.append(_fit5(m.group(1).upper()))
            continue
        if has_marker and LOOSE_ROW.match(line) and ":" not in line:  # rule 2 only inside the Output block
            letters = re.sub(r"[^A-Za-z_]", "", line)
            if letters:
                rows.append(_fit5(letters.upper()))
    if not rows:
        return None, True
    rows = (rows + ["_____"] * 5)[:max(5, len(rows))]
    return list("".join(rows[-5:] if len(rows) >= 5 else rows[:5])), False


def grid_format_ok(text: str) -> bool:
    """True if the output contains 5 well-formed rows of exactly 5 single letters (the requested format)."""
    if "output:" in text.lower():
        text = text[text.lower().rindex("output:") + len("output:"):]
    good = [l for l in text.split("\n") if re.match(r"^\s*[A-Za-z](?:\s+[A-Za-z]){4}\s*$", l)]
    return len(good) >= 5


def grid_scores(board: Optional[List[str]], gold: List[str]) -> dict:
    if board is None:
        return {"letter": 0.0, "word": 0.0, "game": 0.0}
    letter = sum(a == b for a, b in zip(board, gold)) / 25
    word = sum(a == b for a, b in zip(get_ans(board), get_ans(gold))) / 10
    return {"letter": letter, "word": word, "game": float(board == gold)}


def cell_majority(boards: List[Optional[List[str]]]) -> Optional[List[str]]:
    valid = [b for b in boards if b is not None]
    if not valid:
        return None
    out = []
    for i in range(25):
        letters = [b[i] for b in valid if b[i] != "_"]
        if not letters:
            out.append("_")
            continue
        c = Counter(letters)
        best = max(c.values())
        out.append(next(l for l in letters if c[l] == best))
    return out


def board_to_text(board: List[str]) -> str:
    return "Output:\n" + "\n".join(" ".join(board[i * 5:(i + 1) * 5]) for i in range(5))
